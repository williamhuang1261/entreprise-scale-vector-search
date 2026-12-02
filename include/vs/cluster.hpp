#pragma once

// Distributed search on one machine: shard servers (one process each) speaking a small binary
// protocol over TCP, and a coordinator that routes each query to shards, gathers their top-k and
// merges them. Replicas, hedged requests and failover are handled by the coordinator.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vs/common.hpp"
#include "vs/distance.hpp"

namespace vs {

class Index;

namespace cluster {

/// Wire format: every message is a 24-byte header (magic, op, request id, payload length)
/// followed by the payload. Responses echo the request id; an error response sets kError in op.
enum Op : std::uint32_t { kSearch = 1, kInfo = 2, kFaults = 3, kShutdown = 4, kError = 0x80000000u };

struct Frame {
    std::uint32_t op = 0;
    std::uint64_t id = 0;
    std::vector<std::uint8_t> payload;
};
bool read_frame(int fd, Frame& frame);  ///< false on end of stream or error
void write_frame(int fd, const Frame& frame);

/// Injected misbehavior, standing in for a slow network or a busy machine: every request waits
/// `delay_us`, and with probability `straggler_prob` an extra `straggler_us`.
struct Faults {
    double delay_us = 0, straggler_prob = 0, straggler_us = 0;
    std::uint64_t seed = 1;
};

/// Serves searches over one shard. `cores` caps how many searches run at once, so that a shard
/// server models one machine of that size whatever the number of open connections.
class ShardServer {
public:
    ShardServer(std::unique_ptr<Index> index, std::vector<label_t> global_ids, std::size_t cores = 1,
                std::size_t workers = 32);
    ~ShardServer();
    ShardServer(const ShardServer&) = delete;
    ShardServer& operator=(const ShardServer&) = delete;

    /// Listen on 127.0.0.1:`port` (0 = any free port); returns the port.
    std::uint16_t start(std::uint16_t port = 0);
    void stop();
    /// Block until a shutdown request arrives or stop() is called.
    void wait();
    void set_faults(const Faults& faults);
    std::size_t size() const;

private:
    struct Connection;
    class CoreSlot;
    struct Job {
        std::shared_ptr<Connection> conn;
        Frame frame;
    };
    void accept_loop();
    void read_loop(std::shared_ptr<Connection> conn);
    void worker_loop();
    void handle(const Job& job);

    std::unique_ptr<Index> index_;
    std::vector<label_t> ids_;
    std::size_t cores_, workers_;
    int listen_fd_ = -1;
    std::atomic<bool> stopping_{false}, shutdown_requested_{false};
    std::thread acceptor_;
    std::vector<std::thread> threads_;  // workers and connection readers
    std::mutex mutex_;                  // guards jobs_, threads_, faults_, rng_, busy_
    std::condition_variable jobs_cv_, cores_cv_, done_cv_;
    std::deque<Job> jobs_;
    std::size_t busy_ = 0;
    Faults faults_;
    std::uint64_t rng_ = 1;
};

/// A blocking client connection to a shard server.
class Client {
public:
    explicit Client(std::uint16_t port);
    ~Client();
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    int fd() const { return fd_; }
    Frame call(const Frame& request);  ///< send and wait for the matching response
    void set_faults(const Faults& faults);
    std::size_t info_size();
    void shutdown_server();

private:
    int fd_ = -1;
    std::uint64_t next_id_ = 1;
};

struct CoordinatorConfig {
    std::vector<std::vector<std::uint16_t>> shards;  ///< ports of each shard's replicas
    Matrix<float> centroids;    ///< one row per shard for cluster sharding; empty = query every shard
    Metric metric = Metric::L2;
    std::size_t probe = 1;      ///< with centroids: shards queried per query, nearest first
    std::size_t shard_k = 0;    ///< results requested per shard (0 = k)
    std::string search_spec;    ///< search parameters sent to every shard
    double hedge_after_us = 0;  ///< send a backup request to another replica after this long (0 = never)
    double timeout_ms = 2000;   ///< give up on a shard after this long
    std::uint64_t seed = 1;     ///< first replica choice
};

struct QueryResult {
    std::vector<label_t> labels;
    std::vector<float> distances;
    std::size_t shards = 0;      ///< shards asked
    std::size_t requests = 0;    ///< requests sent, including hedges and retries
    std::size_t hedges = 0, retries = 0, failed_shards = 0;
    std::uint64_t distance_computations = 0;
    double server_seconds = 0;   ///< search time summed over the shards that answered
    std::vector<std::uint32_t> shard_ids;  ///< shards asked
};

/// Scatter-gather over shard servers. Not thread-safe: use one coordinator per client thread.
class Coordinator {
public:
    explicit Coordinator(CoordinatorConfig config);
    ~Coordinator();
    Coordinator(const Coordinator&) = delete;
    Coordinator& operator=(const Coordinator&) = delete;
    QueryResult search(const float* query, std::size_t dim, std::size_t k);
    /// Shards a query is routed to (all of them without centroids).
    std::vector<std::uint32_t> route(const float* query, std::size_t dim) const;
    std::size_t live_replicas() const;

private:
    struct Replica {
        int fd = -1;
        bool alive = false;
    };
    bool send(std::size_t shard, std::size_t replica, std::uint64_t id, const Frame& request);
    CoordinatorConfig config_;
    std::vector<std::vector<Replica>> replicas_;
    std::vector<std::size_t> next_replica_;
    std::uint64_t next_id_ = 1;
};

/// Runs shard servers as child processes of this executable (`vsearch serve`).
struct LocalClusterSpec {
    std::filesystem::path exe;       ///< the vsearch binary
    std::filesystem::path work_dir;  ///< where shard files are written
    Metric metric = Metric::L2;
    std::string index_type = "hnsw", build_spec;
    std::size_t replicas = 1, cores = 1;
};

class LocalCluster {
public:
    /// One shard per entry: its vectors and their global ids.
    LocalCluster(const LocalClusterSpec& spec, const std::vector<Matrix<float>>& shards,
                 const std::vector<std::vector<label_t>>& ids);
    ~LocalCluster();
    LocalCluster(const LocalCluster&) = delete;
    LocalCluster& operator=(const LocalCluster&) = delete;
    std::vector<std::vector<std::uint16_t>> ports() const;
    void kill(std::size_t shard, std::size_t replica);  ///< SIGKILL one server: a crash
    void set_faults(const Faults& faults);               ///< on every live server
    /// CPU time (user + system) used so far by all live servers; 0 where unsupported.
    double cpu_seconds() const;

private:
    void terminate_all();
    struct Process {
        int pid = -1;
        std::uint16_t port = 0;
    };
    std::vector<std::vector<Process>> processes_;
};

/// CPU time (user + system) of this process so far.
double process_cpu_seconds();

/// Path of the running executable.
std::filesystem::path current_executable();

}  // namespace cluster
}  // namespace vs
