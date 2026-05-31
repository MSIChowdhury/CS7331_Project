/**
 * pcl_icp.cpp — PCL CPU ICP Baseline
 * ====================================
 * Implements standard Point Cloud Library (PCL) ICP as Baseline 1.
 *
 * Why this baseline:
 *   - Represents a common CPU ICP reference point
 *   - CPU-only: provides a guardrail for registration quality and latency scale
 *   - Uses PCL's kd-tree NN search (the pointer-chasing approach
 *     the study contrasts with DSMEM voxel grids)
 *
 * Compile inside Docker:
 *   g++ -O3 -std=c++17 pcl_icp.cpp \
 *       $(pkg-config --cflags --libs pcl_io pcl_registration) \
 *       -o pcl_icp_baseline
 *
 * Run (from Docker, outputs CSV):
 *   ./pcl_icp_baseline \
 *       --kitti-root /data/kitti \
 *       --sequences 7,8,9,10 \
 *       --output results/csvs/baseline_pcl.csv
 */

#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl/filters/voxel_grid.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using PointT = pcl::PointXYZI;
using Cloud  = pcl::PointCloud<PointT>;

// ── Result for one frame pair ─────────────────────────────────
struct ICPResult {
    int    sequence;
    int    frame_idx;
    int    n_points_src;
    int    n_points_tgt;
    double latency_ms;      // CPU baseline wall time
    float  fitness_score;   // PCL ICP fitness (lower = better)
    bool   converged;
    float  rotation[9];
    float  translation[3];
};

// ── Load KITTI .bin file → PCL cloud ─────────────────────────
Cloud::Ptr loadKittiBin(const fs::path& bin_path) {
    auto cloud = std::make_shared<Cloud>();
    std::ifstream f(bin_path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "Failed to open: " << bin_path << "\n";
        return cloud;
    }
    while (!f.eof()) {
        float x, y, z, intensity;
        f.read(reinterpret_cast<char*>(&x),         sizeof(float));
        f.read(reinterpret_cast<char*>(&y),         sizeof(float));
        f.read(reinterpret_cast<char*>(&z),         sizeof(float));
        f.read(reinterpret_cast<char*>(&intensity), sizeof(float));
        if (f.fail()) break;
        PointT pt;
        pt.x = x; pt.y = y; pt.z = z; pt.intensity = intensity;
        cloud->push_back(pt);
    }
    return cloud;
}

// ── Run PCL ICP on one pair ───────────────────────────────────
ICPResult runPCLICP(
    const Cloud::Ptr& source,
    const Cloud::Ptr& target,
    int sequence,
    int frame_idx,
    int max_iters = 50
) {
    ICPResult result{};
    result.sequence  = sequence;
    result.frame_idx = frame_idx;
    result.n_points_src = static_cast<int>(source->size());
    result.n_points_tgt = static_cast<int>(target->size());

    // Downsample (matches our voxel ICP 0.1m voxel default)
    auto src_ds = std::make_shared<Cloud>();
    auto tgt_ds = std::make_shared<Cloud>();
    pcl::VoxelGrid<PointT> vg;
    vg.setLeafSize(0.1f, 0.1f, 0.1f);
    vg.setInputCloud(source); vg.filter(*src_ds);
    vg.setInputCloud(target); vg.filter(*tgt_ds);

    pcl::IterativeClosestPoint<PointT, PointT> icp;
    icp.setMaximumIterations(max_iters);
    icp.setMaxCorrespondenceDistance(0.5);   // 0.5m
    icp.setTransformationEpsilon(1e-6);
    icp.setInputSource(src_ds);
    icp.setInputTarget(tgt_ds);

    auto t0 = std::chrono::high_resolution_clock::now();
    Cloud output;
    icp.align(output);
    auto t1 = std::chrono::high_resolution_clock::now();

    result.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    result.converged  = icp.hasConverged();
    result.fitness_score = static_cast<float>(icp.getFitnessScore());

    // Extract transform
    auto T = icp.getFinalTransformation();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            result.rotation[r * 3 + c] = T(r, c);
    for (int i = 0; i < 3; ++i)
        result.translation[i] = T(i, 3);

    return result;
}

// ── CSV writer ────────────────────────────────────────────────
void writeCSVHeader(std::ofstream& f) {
    f << "method,sequence,frame_idx,n_points_src,n_points_tgt,"
      << "observed_latency_ms,fitness_score,converged\n";
}

void writeCSVRow(std::ofstream& f, const ICPResult& r) {
    f << "PCL_CPU_ICP," << r.sequence << "," << r.frame_idx << ","
      << r.n_points_src << "," << r.n_points_tgt << ","
      << r.latency_ms << "," << r.fitness_score << ","
      << (r.converged ? "true" : "false") << "\n";
}

// ── Main ──────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    // Simple arg parsing (no external dep)
    std::string kitti_root = "/data/kitti";
    std::string output_csv = "results/csvs/baseline_pcl.csv";
    std::vector<int> sequences = {7, 8, 9, 10};
    int max_iters = 50;

    for (int i = 1; i < argc - 1; ++i) {
        std::string arg = argv[i];
        if (arg == "--kitti-root")  kitti_root = argv[i + 1];
        if (arg == "--output")      output_csv = argv[i + 1];
        if (arg == "--max-iters")   max_iters  = std::stoi(argv[i + 1]);
    }

    std::ofstream csv_out(output_csv);
    if (!csv_out.is_open()) {
        std::cerr << "Cannot open output CSV: " << output_csv << "\n";
        return 1;
    }
    writeCSVHeader(csv_out);

    for (int seq : sequences) {
        fs::path velo_dir = fs::path(kitti_root) / "sequences"
                            / (seq < 10 ? "0" + std::to_string(seq) : std::to_string(seq))
                            / "velodyne";

        if (!fs::exists(velo_dir)) {
            std::cerr << "Velodyne dir not found: " << velo_dir << "\n";
            continue;
        }

        std::vector<fs::path> bins;
        for (auto& e : fs::directory_iterator(velo_dir))
            if (e.path().extension() == ".bin")
                bins.push_back(e.path());
        std::sort(bins.begin(), bins.end());

        std::cout << "Sequence " << seq << ": " << bins.size() << " frames\n";

        for (int i = 0; i + 1 < static_cast<int>(bins.size()); ++i) {
            auto src = loadKittiBin(bins[i]);
            auto tgt = loadKittiBin(bins[i + 1]);

            auto result = runPCLICP(src, tgt, seq, i, max_iters);
            writeCSVRow(csv_out, result);

            if (i % 50 == 0)
                std::printf("  seq=%02d frame=%d latency=%.1fms converged=%s\n",
                            seq, i, result.latency_ms, result.converged ? "yes" : "no");
        }
    }

    std::cout << "Done. Results: " << output_csv << "\n";
    return 0;
}
