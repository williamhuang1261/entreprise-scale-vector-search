#include "vs/cluster.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>

#include <sys/resource.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#endif

#include "bytes.hpp"
#include "vs/index.hpp"
#include "vs/io.hpp"
#include "vs/system.hpp"

extern char** environ;

namespace vs::cluster {
namespace {

using detail::ByteReader;
using detail::put;
using detail::put_bytes;

constexpr std::uint32_t kMagic = 0x50525356;  // "VSRP"
using Clock = std::chrono::steady_clock;

bool read_exact(int fd, void* out, std::size_t n) {
    auto* p = static_cast<std::uint8_t*>(out);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= static_cast<std::size_t>(r);
    }
    return true;
}

void configure_socket(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

int connect_local(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("cannot connect to shard server on port " + std::to_string(port));
    }
    configure_socket(fd);
    if (fd >= FD_SETSIZE) {  // the coordinator waits with select()
        ::close(fd);
        throw std::runtime_error("too many open connections for select()");
    }
    return fd;
}

Frame error_frame(std::uint64_t id, const std::string& message) {
    Frame f{kError, id, {}};
    put_bytes(f.payload, message.data(), message.size());
    return f;
}

// The search message, both directions, in one place.
//   request:  k, nq, dim (u32 each), spec length (u32), spec bytes, nq * dim floats
//   response: nq, k (u32), distance computations (u64), search seconds (f64), nq * k labels (i64),
//             nq * k distances (f32)
struct SearchRequest {
    std::uint32_t k = 0, nq = 0, dim = 0;
    std::string spec;
    std::vector<float> queries;
};
struct SearchResponse {
    std::uint32_t nq = 0, k = 0;
    std::uint64_t distance_computations = 0;
    double seconds = 0;
    std::vector<label_t> labels;
    std::vector<float> distances;
};

std::vector<std::uint8_t> encode(std::uint32_t k, std::uint32_t nq, std::uint32_t dim, const std::string& spec, const float* queries) {
    std::vector<std::uint8_t> out;
    put(out, k);
    put(out, nq);
    put(out, dim);
    put(out, static_cast<std::uint32_t>(spec.size()));
    put_bytes(out, spec.data(), spec.size());
    put_bytes(out, queries, static_cast<std::size_t>(nq) * dim * sizeof(float));
    return out;
}

SearchRequest decode_request(const std::vector<std::uint8_t>& payload) {
    ByteReader in{payload};
    SearchRequest r;
    r.k = in.get<std::uint32_t>();
    r.nq = in.get<std::uint32_t>();
    r.dim = in.get<std::uint32_t>();
    const auto spec_len = in.get<std::uint32_t>();
    if (spec_len > in.remaining()) throw std::runtime_error("malformed message");  // before allocating
    r.spec.resize(spec_len);
    in.bytes(r.spec.data(), spec_len);
    if (static_cast<std::uint64_t>(r.nq) * r.dim * sizeof(float) != in.remaining()) throw std::runtime_error("malformed message");
    r.queries.resize(static_cast<std::size_t>(r.nq) * r.dim);
    in.bytes(r.queries.data(), r.queries.size() * sizeof(float));
    return r;
}

std::vector<std::uint8_t> encode(const SearchResponse& r) {
    std::vector<std::uint8_t> out;
    put(out, r.nq);
    put(out, r.k);
    put(out, r.distance_computations);
    put(out, r.seconds);
    put_bytes(out, r.labels.data(), r.labels.size() * sizeof(label_t));
    put_bytes(out, r.distances.data(), r.distances.size() * sizeof(float));
    return out;
}

SearchResponse decode_response(const std::vector<std::uint8_t>& payload) {
    ByteReader in{payload};
    SearchResponse r;
    r.nq = in.get<std::uint32_t>();
    r.k = in.get<std::uint32_t>();
    r.distance_computations = in.get<std::uint64_t>();
    r.seconds = in.get<double>();
    const std::size_t count = static_cast<std::size_t>(r.nq) * r.k;
    if (count * (sizeof(label_t) + sizeof(float)) != in.remaining()) throw std::runtime_error("malformed message");
    r.labels.resize(count);
    r.distances.resize(count);
    in.bytes(r.labels.data(), count * sizeof(label_t));
    in.bytes(r.distances.data(), count * sizeof(float));
    return r;
}

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

}  // namespace

bool read_frame(int fd, Frame& frame) {
    std::uint8_t header[24];
    if (!read_exact(fd, header, sizeof(header))) return false;
    std::uint32_t magic;
    std::uint64_t len;
    std::memcpy(&magic, header, 4);
    std::memcpy(&frame.op, header + 4, 4);
    std::memcpy(&frame.id, header + 8, 8);
    std::memcpy(&len, header + 16, 8);
    if (magic != kMagic || len > (1ull << 30)) return false;  // 1 GiB: far above any real message
    frame.payload.resize(static_cast<std::size_t>(len));
    return read_exact(fd, frame.payload.data(), frame.payload.size());
}

void write_frame(int fd, const Frame& frame) {
    std::vector<std::uint8_t> buf;
    buf.reserve(24 + frame.payload.size());
    put(buf, kMagic);
    put(buf, frame.op);
    put(buf, frame.id);
    put(buf, static_cast<std::uint64_t>(frame.payload.size()));
    buf.insert(buf.end(), frame.payload.begin(), frame.payload.end());
    std::size_t done = 0;
    while (done < buf.size()) {
        const ssize_t n = ::write(fd, buf.data() + done, buf.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("connection lost");
        done += static_cast<std::size_t>(n);
    }
}

// ---- server -------------------------------------------------------------------------------------

struct ShardServer::Connection {
    int fd;
    std::mutex write_mutex;
    explicit Connection(int f) : fd(f) {}
    ~Connection() { ::close(fd); }
    void send(const Frame& f) {
        std::lock_guard lock(write_mutex);
        try {
            write_frame(fd, f);
        } catch (const std::exception&) {
            // The client went away; nothing to tell it.
        }
    }
};

ShardServer::ShardServer(std::unique_ptr<Index> index, std::vector<label_t> global_ids, std::size_t cores, std::size_t workers)
    : index_(std::move(index)), ids_(std::move(global_ids)), cores_(std::max<std::size_t>(1, cores)),
      workers_(std::max<std::size_t>(1, workers)) {
    if (ids_.size() != index_->size()) throw std::invalid_argument("ShardServer: one global id per vector is required");
}

ShardServer::~ShardServer() { stop(); }

/// Holds one of the server's search cores for its lifetime (waits until one is free).
class ShardServer::CoreSlot {
public:
    explicit CoreSlot(ShardServer& s) : s_(s) {
        std::unique_lock lock(s_.mutex_);
        s_.cores_cv_.wait(lock, [&] { return s_.stopping_ || s_.busy_ < s_.cores_; });
        ++s_.busy_;
    }
    ~CoreSlot() {
        {
            std::lock_guard lock(s_.mutex_);
            --s_.busy_;
        }
        s_.cores_cv_.notify_one();
    }
    CoreSlot(const CoreSlot&) = delete;
    CoreSlot& operator=(const CoreSlot&) = delete;

private:
    ShardServer& s_;
};

std::size_t ShardServer::size() const { return index_->size(); }

std::uint16_t ShardServer::start(std::uint16_t port) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(listen_fd_, 256) != 0)
        throw std::runtime_error("cannot listen on port " + std::to_string(port) + ": " + std::strerror(errno));
    socklen_t len = sizeof(addr);
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
    for (std::size_t i = 0; i < workers_; ++i) threads_.emplace_back([this] { worker_loop(); });
    acceptor_ = std::thread([this] { accept_loop(); });
    return ntohs(addr.sin_port);
}

void ShardServer::stop() {
    if (stopping_.exchange(true)) return;
    jobs_cv_.notify_all();
    cores_cv_.notify_all();
    done_cv_.notify_all();
    if (acceptor_.joinable()) acceptor_.join();
    // The acceptor has stopped, so threads_ no longer grows.
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    if (listen_fd_ >= 0) ::close(listen_fd_);
    listen_fd_ = -1;
}

void ShardServer::wait() {
    std::unique_lock lock(mutex_);
    done_cv_.wait(lock, [&] { return shutdown_requested_.load() || stopping_.load(); });
}

void ShardServer::set_faults(const Faults& faults) {
    std::lock_guard lock(mutex_);
    faults_ = faults;
    rng_ = faults.seed * 0x9E3779B97F4A7C15ull + 1;
}

void ShardServer::accept_loop() {
    while (!stopping_) {
        pollfd p{listen_fd_, POLLIN, 0};
        if (::poll(&p, 1, 50) <= 0) continue;
        const int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) continue;
        configure_socket(fd);
        auto conn = std::make_shared<Connection>(fd);
        std::lock_guard lock(mutex_);
        threads_.emplace_back([this, conn] { read_loop(conn); });
    }
}

void ShardServer::read_loop(std::shared_ptr<Connection> conn) {
    // Requests are handed to the worker pool, so one connection can have many in flight and
    // responses may come back out of order (the client matches them by id).
    while (!stopping_) {
        pollfd p{conn->fd, POLLIN, 0};
        if (::poll(&p, 1, 50) <= 0) continue;
        Frame f;
        if (!read_frame(conn->fd, f)) return;
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back({conn, std::move(f)});
        }
        jobs_cv_.notify_one();
    }
}

void ShardServer::worker_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock lock(mutex_);
            jobs_cv_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (stopping_) return;
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        handle(job);
    }
}

void ShardServer::handle(const Job& job) {
    const Frame& req = job.frame;
    try {
        Frame resp{req.op, req.id, {}};
        ByteReader in{req.payload};  // small messages; search has its own decoder
        switch (req.op) {
            case kSearch: {
                const SearchRequest q = decode_request(req.payload);
                if (q.dim != index_->dim()) throw std::invalid_argument("dimension mismatch");
                // Injected delay first, without holding a core: a slow network or a paused process.
                double delay_us;
                {
                    std::lock_guard lock(mutex_);
                    delay_us = faults_.delay_us;
                    rng_ ^= rng_ << 13, rng_ ^= rng_ >> 7, rng_ ^= rng_ << 17;
                    if (faults_.straggler_prob > 0 && static_cast<double>(rng_ >> 11) * 0x1.0p-53 < faults_.straggler_prob)
                        delay_us += faults_.straggler_us;
                }
                if (delay_us > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(delay_us));
                SearchResult r;
                Timer timer;
                {
                    const CoreSlot slot(*this);
                    r = index_->search({q.queries.data(), q.nq, q.dim}, q.k, {1, Params::parse(q.spec)});
                }
                SearchResponse out;
                out.nq = q.nq;
                out.k = q.k;
                out.distance_computations = r.distance_computations;
                out.seconds = timer.seconds();
                for (auto& l : r.labels) l = l >= 0 ? ids_[static_cast<std::size_t>(l)] : -1;  // local -> global
                out.labels = std::move(r.labels);
                out.distances = std::move(r.distances);
                resp.payload = encode(out);
                break;
            }
            case kInfo:
                put(resp.payload, static_cast<std::uint64_t>(index_->size()));
                put(resp.payload, static_cast<std::uint64_t>(index_->dim()));
                break;
            case kFaults: {
                Faults f;
                f.delay_us = in.get<double>();
                f.straggler_prob = in.get<double>();
                f.straggler_us = in.get<double>();
                f.seed = in.get<std::uint64_t>();
                set_faults(f);
                break;
            }
            case kShutdown:
                job.conn->send(resp);
                shutdown_requested_ = true;
                done_cv_.notify_all();
                return;
            default:
                throw std::invalid_argument("unknown op " + std::to_string(req.op));
        }
        job.conn->send(resp);
    } catch (const std::exception& e) {
        job.conn->send(error_frame(req.id, e.what()));
    }
}

// ---- client ---------------------------------------------------------------------------------------

Client::Client(std::uint16_t port) : fd_(connect_local(port)) {}
Client::~Client() {
    if (fd_ >= 0) ::close(fd_);
}

Frame Client::call(const Frame& request) {
    Frame req = request;
    req.id = next_id_++;
    write_frame(fd_, req);
    Frame resp;
    do {
        if (!read_frame(fd_, resp)) throw std::runtime_error("connection lost");
    } while (resp.id != req.id);
    if (resp.op & kError) throw std::runtime_error("server error: " + std::string(resp.payload.begin(), resp.payload.end()));
    return resp;
}

void Client::set_faults(const Faults& faults) {
    Frame f{kFaults, 0, {}};
    put(f.payload, faults.delay_us);
    put(f.payload, faults.straggler_prob);
    put(f.payload, faults.straggler_us);
    put(f.payload, faults.seed);
    call(f);
}

std::size_t Client::info_size() {
    const Frame r = call({kInfo, 0, {}});
    ByteReader in{r.payload};
    return static_cast<std::size_t>(in.get<std::uint64_t>());
}

void Client::shutdown_server() { call({kShutdown, 0, {}}); }

// ---- coordinator ------------------------------------------------------------------------------------

Coordinator::Coordinator(CoordinatorConfig config) : config_(std::move(config)) {
    if (config_.shards.empty()) throw std::invalid_argument("Coordinator: no shards");
    if (!config_.centroids.empty() && config_.centroids.rows() != config_.shards.size())
        throw std::invalid_argument("Coordinator: one centroid per shard is required");
    replicas_.resize(config_.shards.size());
    next_replica_.resize(config_.shards.size());
    for (std::size_t s = 0; s < config_.shards.size(); ++s) {
        for (const auto port : config_.shards[s]) {
            Replica r;
            try {
                r.fd = connect_local(port);
                r.alive = true;
            } catch (const std::exception&) {
                // An unreachable replica is just a dead one.
            }
            replicas_[s].push_back(r);
        }
        next_replica_[s] = static_cast<std::size_t>((config_.seed + s) % std::max<std::size_t>(1, replicas_[s].size()));
    }
}

Coordinator::~Coordinator() {
    for (auto& shard : replicas_)
        for (auto& r : shard)
            if (r.fd >= 0) ::close(r.fd);
}

std::size_t Coordinator::live_replicas() const {
    std::size_t n = 0;
    for (const auto& shard : replicas_)
        for (const auto& r : shard) n += r.alive;
    return n;
}

std::vector<std::uint32_t> Coordinator::route(const float* query, std::size_t dim) const {
    const std::size_t shards = config_.shards.size();
    std::vector<std::uint32_t> all(shards);
    for (std::uint32_t s = 0; s < shards; ++s) all[s] = s;
    if (config_.centroids.empty() || config_.probe >= shards) return all;
    std::vector<float> q(query, query + dim);
    if (config_.metric == Metric::Cosine) normalize(q.data(), dim);
    std::vector<std::pair<float, std::uint32_t>> d;
    for (std::uint32_t s = 0; s < shards; ++s) d.push_back({distance(config_.metric, q.data(), config_.centroids.row(s), dim), s});
    std::partial_sort(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(config_.probe), d.end());
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < config_.probe; ++i) out.push_back(d[i].second);
    return out;
}

bool Coordinator::send(std::size_t shard, std::size_t replica, std::uint64_t id, const Frame& request) {
    Replica& r = replicas_[shard][replica];
    if (!r.alive) return false;
    Frame f = request;
    f.id = id;
    try {
        write_frame(r.fd, f);
        return true;
    } catch (const std::exception&) {
        r.alive = false;
        return false;
    }
}

QueryResult Coordinator::search(const float* query, std::size_t dim, std::size_t k) {
    QueryResult result;
    result.shard_ids = route(query, dim);
    result.shards = result.shard_ids.size();
    const std::size_t shard_k = config_.shard_k ? config_.shard_k : k;
    const Frame request{kSearch, 0,
                        encode(static_cast<std::uint32_t>(shard_k), 1, static_cast<std::uint32_t>(dim), config_.search_spec, query)};

    struct ShardState {
        std::uint32_t shard;
        std::vector<char> tried;
        std::size_t outstanding = 0;
        bool done = false, hedged = false;
    };
    struct Sent {
        std::size_t state, replica;
    };
    std::vector<ShardState> states;
    std::unordered_map<std::uint64_t, Sent> sent;  // request id -> who it went to
    const auto start = Clock::now();

    // Send one request for shard state `i` to the next live replica it has not tried yet.
    auto dispatch = [&](std::size_t i) {
        ShardState& st = states[i];
        const std::size_t replicas = replicas_[st.shard].size();
        for (std::size_t attempt = 0; attempt < replicas; ++attempt) {
            const std::size_t rep = next_replica_[st.shard];
            next_replica_[st.shard] = (rep + 1) % replicas;
            if (st.tried[rep] || !replicas_[st.shard][rep].alive) continue;
            st.tried[rep] = 1;
            const std::uint64_t id = next_id_++;
            if (!send(st.shard, rep, id, request)) continue;
            sent[id] = {i, rep};
            ++st.outstanding;
            ++result.requests;
            return true;
        }
        return false;
    };
    for (const auto s : result.shard_ids) {
        states.push_back({s, std::vector<char>(replicas_[s].size(), 0)});
        if (!dispatch(states.size() - 1)) {
            states.back().done = true;
            ++result.failed_shards;
        }
    }

    std::vector<std::pair<float, label_t>> merged;
    // A replica died: retry each of its pending requests on another replica.
    auto replica_lost = [&](std::size_t shard, std::size_t rep) {
        replicas_[shard][rep].alive = false;
        // Collect first: dispatching inserts into `sent`, which would invalidate an iterator.
        std::vector<std::size_t> orphaned;
        for (auto it = sent.begin(); it != sent.end();) {
            if (states[it->second.state].shard == shard && it->second.replica == rep) {
                --states[it->second.state].outstanding;
                orphaned.push_back(it->second.state);
                it = sent.erase(it);
            } else {
                ++it;
            }
        }
        for (const std::size_t i : orphaned) {
            ShardState& st = states[i];
            if (st.done || st.outstanding > 0) continue;
            if (dispatch(i)) {
                ++result.retries;
            } else {
                st.done = true;
                ++result.failed_shards;
            }
        }
    };
    std::vector<pollfd> fds;
    std::vector<std::pair<std::size_t, std::size_t>> fd_owner;
    while (std::any_of(states.begin(), states.end(), [](const ShardState& s) { return !s.done; })) {
        const double elapsed_us = seconds_since(start) * 1e6;
        if (elapsed_us > config_.timeout_ms * 1e3) {
            for (auto& st : states)
                if (!st.done) {
                    st.done = true;
                    ++result.failed_shards;
                }
            break;
        }
        // Hedge: a shard that has not answered in time gets a backup request on another replica.
        double wait_us = config_.timeout_ms * 1e3 - elapsed_us;
        if (config_.hedge_after_us > 0) {
            for (std::size_t i = 0; i < states.size(); ++i) {
                ShardState& st = states[i];
                if (st.done || st.hedged) continue;
                if (elapsed_us >= config_.hedge_after_us) {
                    st.hedged = true;
                    if (dispatch(i)) ++result.hedges;
                } else {
                    wait_us = std::min(wait_us, config_.hedge_after_us - elapsed_us);
                }
            }
        }
        fds.clear();
        fd_owner.clear();
        for (const auto& [id, s] : sent) {
            const std::size_t shard = states[s.state].shard;
            const int fd = replicas_[shard][s.replica].fd;
            if (std::none_of(fds.begin(), fds.end(), [&](const pollfd& p) { return p.fd == fd; })) {
                fds.push_back({fd, POLLIN, 0});
                fd_owner.push_back({shard, s.replica});
            }
        }
        if (fds.empty()) continue;  // everything outstanding was lost and re-dispatched (or failed)
        // select() rather than poll(): hedging deadlines need microseconds, poll() takes milliseconds.
        fd_set readable;
        FD_ZERO(&readable);
        int max_fd = 0;
        for (const auto& p : fds) {
            FD_SET(p.fd, &readable);
            max_fd = std::max(max_fd, p.fd);
        }
        const auto wait = static_cast<long long>(std::max(0.0, wait_us));
        timeval tv{static_cast<decltype(tv.tv_sec)>(wait / 1000000), static_cast<decltype(tv.tv_usec)>(wait % 1000000)};
        if (::select(max_fd + 1, &readable, nullptr, nullptr, &tv) <= 0) continue;
        for (std::size_t f = 0; f < fds.size(); ++f) {
            if (!FD_ISSET(fds[f].fd, &readable)) continue;
            const auto [shard, rep] = fd_owner[f];
            Frame resp;
            if (!read_frame(fds[f].fd, resp)) {
                replica_lost(shard, rep);
                continue;
            }
            const auto it = sent.find(resp.id);
            if (it == sent.end()) continue;  // the loser of a hedge, or a reply to an earlier query
            ShardState& st = states[it->second.state];
            sent.erase(it);
            --st.outstanding;
            if (st.done) continue;
            if (resp.op & kError) {
                if (st.outstanding == 0 && !dispatch(static_cast<std::size_t>(&st - states.data()))) {
                    st.done = true;
                    ++result.failed_shards;
                }
                continue;
            }
            st.done = true;
            const SearchResponse answer = decode_response(resp.payload);
            result.distance_computations += answer.distance_computations;
            result.server_seconds += answer.seconds;
            for (std::size_t j = 0; j < answer.labels.size(); ++j)
                if (answer.labels[j] >= 0) merged.push_back({answer.distances[j], answer.labels[j]});
        }
    }
    // Requests still in flight (hedge losers) are left to arrive; later reads skip them by id.
    const std::size_t keep = std::min(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end());
    result.labels.assign(k, -1);
    result.distances.assign(k, 0.0f);
    for (std::size_t j = 0; j < keep; ++j) {
        result.labels[j] = merged[j].second;
        result.distances[j] = merged[j].first;
    }
    return result;
}

// ---- local cluster ------------------------------------------------------------------------------------

std::filesystem::path current_executable() {
#if defined(__APPLE__)
    char buf[4096];
    std::uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) return std::filesystem::canonical(buf);
#else
    std::error_code ec;
    auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) return p;
#endif
    throw std::runtime_error("cannot find the running executable");
}

LocalCluster::LocalCluster(const LocalClusterSpec& spec, const std::vector<Matrix<float>>& shards,
                           const std::vector<std::vector<label_t>>& ids) {
    std::signal(SIGPIPE, SIG_IGN);
    std::filesystem::create_directories(spec.work_dir);
    processes_.resize(shards.size());
    std::vector<std::vector<FILE*>> pending(shards.size());
    try {
        for (std::size_t s = 0; s < shards.size(); ++s) {
            const auto vec_path = spec.work_dir / ("shard" + std::to_string(s) + ".fbin");
            const auto ids_path = spec.work_dir / ("shard" + std::to_string(s) + ".ibin");
            write_bin<float>(vec_path, shards[s].view());
            Matrix<std::int32_t> id_matrix(ids[s].size(), 1);
            for (std::size_t i = 0; i < ids[s].size(); ++i) id_matrix.data()[i] = static_cast<std::int32_t>(ids[s][i]);
            write_bin<std::int32_t>(ids_path, id_matrix.view());
            for (std::size_t r = 0; r < spec.replicas; ++r) {
                int pipe_fds[2];
                if (::pipe(pipe_fds) != 0) throw std::runtime_error("pipe() failed");
                std::vector<std::string> args{spec.exe.string(), "serve", "--vectors=" + vec_path.string(),
                                              "--ids=" + ids_path.string(), "--metric=" + std::string(to_string(spec.metric)),
                                              "--index=" + spec.index_type, "--build=" + spec.build_spec,
                                              "--cores=" + std::to_string(spec.cores), "--port=0"};
                std::vector<char*> argv;
                for (auto& a : args) argv.push_back(a.data());
                argv.push_back(nullptr);
                posix_spawn_file_actions_t actions;
                posix_spawn_file_actions_init(&actions);
                posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
                posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
                pid_t pid;
                const int rc = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
                posix_spawn_file_actions_destroy(&actions);
                ::close(pipe_fds[1]);
                if (rc != 0) {
                    ::close(pipe_fds[0]);
                    throw std::runtime_error("cannot start shard server: " + std::string(std::strerror(rc)));
                }
                processes_[s].push_back({pid, 0});
                pending[s].push_back(::fdopen(pipe_fds[0], "r"));
            }
        }
        // Servers build their indexes in parallel; each prints "ready <port>" when it listens.
        for (std::size_t s = 0; s < shards.size(); ++s)
            for (std::size_t r = 0; r < spec.replicas; ++r) {
                char line[128] = {};
                FILE* f = pending[s][r];
                pending[s][r] = nullptr;
                const bool ok = std::fgets(line, sizeof(line), f) != nullptr;
                std::fclose(f);
                unsigned port = 0;
                if (!ok || std::sscanf(line, "ready %u", &port) != 1)
                    throw std::runtime_error("shard server " + std::to_string(s) + " failed to start");
                processes_[s][r].port = static_cast<std::uint16_t>(port);
            }
    } catch (...) {
        for (auto& v : pending)
            for (FILE* f : v)
                if (f) std::fclose(f);
        terminate_all();
        throw;
    }
}

LocalCluster::~LocalCluster() { terminate_all(); }

void LocalCluster::terminate_all() {
    for (auto& shard : processes_)
        for (auto& p : shard)
            if (p.pid > 0) {
                ::kill(p.pid, SIGTERM);
                ::waitpid(p.pid, nullptr, 0);
                p.pid = -1;
            }
}

std::vector<std::vector<std::uint16_t>> LocalCluster::ports() const {
    std::vector<std::vector<std::uint16_t>> out;
    for (const auto& shard : processes_) {
        out.emplace_back();
        for (const auto& p : shard) out.back().push_back(p.port);
    }
    return out;
}

void LocalCluster::kill(std::size_t shard, std::size_t replica) {
    auto& p = processes_.at(shard).at(replica);
    if (p.pid <= 0) return;
    ::kill(p.pid, SIGKILL);
    ::waitpid(p.pid, nullptr, 0);
    p.pid = -1;
}

void LocalCluster::set_faults(const Faults& faults) {
    std::uint64_t seed = faults.seed;
    for (const auto& shard : processes_)
        for (const auto& p : shard) {
            if (p.pid <= 0) continue;
            Faults f = faults;
            f.seed = seed++;  // independent stragglers per server
            Client(p.port).set_faults(f);
        }
}

double LocalCluster::cpu_seconds() const {
    double total = 0;
#if defined(__APPLE__)
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    for (const auto& shard : processes_)
        for (const auto& p : shard) {
            rusage_info_v2 info{};
            if (p.pid <= 0 || proc_pid_rusage(p.pid, RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t*>(&info)) != 0) continue;
            // Times are in mach absolute time units.
            total += static_cast<double>(info.ri_user_time + info.ri_system_time) * tb.numer / tb.denom * 1e-9;
        }
#endif
    return total;
}

double process_cpu_seconds() {
    rusage u{};
    ::getrusage(RUSAGE_SELF, &u);
    return static_cast<double>(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + static_cast<double>(u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
}

}  // namespace vs::cluster
