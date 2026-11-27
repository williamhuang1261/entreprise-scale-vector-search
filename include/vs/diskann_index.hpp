#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vs/disk.hpp"
#include "vs/index.hpp"
#include "vs/quantizers.hpp"

namespace vs {

/// SSD-resident graph index in the style of DiskANN (Subramanya et al., 2019).
///
/// RAM holds only PQ codes (to rank candidates), the node layout and an optional node cache.
/// The SSD file holds, for every node, its full vector and its neighbor list, packed into
/// 4 KB sectors. A query runs a beam search on the Vamana graph: each step reads the sectors
/// of the `beam` closest unexpanded candidates in one batch, ranks their neighbors with PQ,
/// and keeps the exact distances of the nodes it read for the final ranking.
///
/// Build parameters:
///   R=32, L=100, alpha=1.2, seed=7, repair=1, entries=1   Vamana graph (see vamana_index.hpp)
///   M=<dim/4>                         PQ sub-quantizers for in-RAM navigation codes
///   layout=pack|bfs|cluster|id        order of nodes on disk:
///                                     id: original order; bfs: breadth-first from the medoid;
///                                     pack: each node with its neighbors in the same sector;
///                                     cluster: k-means order (nearby vectors together)
///   sector=4096                       I/O unit in bytes
///   file=<temp file>                  where to write the SSD file
/// Search parameters:
///   ef=64        candidate list size (raised to k)
///   beam=4       nodes expanded (sectors read) per step: the I/O queue depth of one query
///   io=parallel|pool|sync|mmap   parallel: one concurrent batch per step (Grand Central Dispatch);
///                           pool: the same batch on persistent spinning I/O threads (no wake-up
///                           latency); sync: one read at a time; mmap: memory-mapped file
///                           (page faults instead of reads)
///   cache=nocache|os        nocache bypasses the OS file cache, so every read hits the SSD
///   cache_nodes=0           keep the records of this many nodes nearest the medoid (BFS) in RAM
///   reuse=1                 a sector read earlier in the same query is not read again
class DiskAnnIndex final : public Index {
public:
    explicit DiskAnnIndex(IndexConfig config);
    ~DiskAnnIndex() override;

    std::string_view type() const override { return "diskann"; }
    std::size_t size() const override { return n_; }
    std::size_t memory_bytes() const override;  ///< RAM only; the SSD file is reported in stats()
    std::map<std::string, double> stats() const override;

    void build(MatrixView<float> base) override;
    void build_owned(Matrix<float>&& base) override;
    void add(MatrixView<float> vectors) override;
    SearchResult search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const override;

protected:
    void save_payload(BinaryWriter& out) const override;
    void load_payload(BinaryReader& in) override;

private:
    struct Location {
        std::uint64_t offset;  // aligned file offset of the sector(s) holding the node
        std::uint32_t bytes;   // bytes to read (one or more whole sectors)
        std::uint32_t within;  // record offset inside that read
    };
    Location locate(std::uint32_t node) const;
    void set_cache_nodes(std::size_t count) const;

    // parameters
    std::size_t m_, sector_;
    std::string layout_, file_param_;
    Params graph_params_;

    // state
    std::size_t n_ = 0, record_bytes_ = 0, nodes_per_sector_ = 0, sectors_per_node_ = 0, max_degree_ = 0;
    std::uint32_t medoid_ = 0;
    std::vector<std::uint32_t> entries_;  // search entry points (medoid first)
    std::unique_ptr<ProductQuantizer> pq_;
    std::vector<std::uint8_t> codes_;       // n * M
    std::vector<std::uint32_t> position_;   // node -> slot on disk
    std::vector<std::uint32_t> bfs_order_;  // node cache order
    std::string path_;
    bool temporary_file_ = false;
    mutable BlockFile file_;
    mutable const std::uint8_t* mapping_ = nullptr;
    mutable std::mutex cache_mutex_;
    mutable std::vector<std::uint8_t> cache_records_;
    mutable std::vector<std::int32_t> cache_slot_;  // node -> index in cache_records_, -1 if absent
    mutable std::size_t cached_ = 0;
    double graph_seconds_ = 0, layout_seconds_ = 0;
};

}  // namespace vs
