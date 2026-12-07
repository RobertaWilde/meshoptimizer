#include "../src/meshoptimizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main()
{
	const unsigned int grid_width = 1000;
	const unsigned int grid_height = 500;
	const size_t vertex_count = (grid_height + 1) * (grid_width + 1);
	const size_t triangle_count = grid_height * grid_width * 2;

	std::vector<unsigned int> indices(triangle_count * 3);

	for (unsigned int y = 0; y < grid_height; ++y)
		for (unsigned int x = 0; x < grid_width; ++x)
		{
			size_t triangle = (y * grid_width + x) * 2;

			indices[triangle * 3 + 0] = y * (grid_width + 1) + x;
			indices[triangle * 3 + 1] = y * (grid_width + 1) + x + 1;
			indices[triangle * 3 + 2] = (y + 1) * (grid_width + 1) + x;

			indices[triangle * 3 + 3] = (y + 1) * (grid_width + 1) + x;
			indices[triangle * 3 + 4] = y * (grid_width + 1) + x + 1;
			indices[triangle * 3 + 5] = (y + 1) * (grid_width + 1) + x + 1;
		}

	std::vector<unsigned int> order(triangle_count);

	for (size_t i = 0; i < triangle_count; ++i)
		order[i] = unsigned(i);

	std::mt19937 rng(1234);
	std::shuffle(order.begin(), order.end(), rng);

	std::vector<unsigned int> shuffled(triangle_count * 3);

	for (size_t i = 0; i < triangle_count; ++i)
		memcpy(&shuffled[i * 3], &indices[order[i] * 3], 3 * sizeof(unsigned int));

	meshopt_VertexCacheStatistics before = meshopt_analyzeVertexCache(&shuffled[0], shuffled.size(), vertex_count, 16, 0, 0);

	std::vector<unsigned int> optimized(shuffled.size());
	std::vector<meshopt_VertexCacheRecord> records(triangle_count);

	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	meshopt_VertexCacheStatistics after = meshopt_optimizeVertexCacheFifoWithStats(&optimized[0], &records[0], &shuffled[0], shuffled.size(), vertex_count, 16);
	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();

	double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

	unsigned int record_hits = 0;

	for (size_t i = 0; i < triangle_count; ++i)
		record_hits += records[i].hits;

	bool valid = after.cache_hits + after.cache_misses == shuffled.size() && record_hits == after.cache_hits;

	printf("triangles: %zu\n", triangle_count);
	printf("cache size: 16\n");
	printf("reorder + evaluate: %.1f ms\n", elapsed_ms);
	printf("hit rate before: %.4f\n", before.hit_rate);
	printf("hit rate after: %.4f\n", after.hit_rate);
	printf("cache hits: %u\n", after.cache_hits);
	printf("cache misses: %u\n", after.cache_misses);
	printf("record hits: %u\n", record_hits);

	if (!valid)
	{
		printf("result: invalid statistics\n");
		return 2;
	}

	bool within_threshold = elapsed_ms <= 1000;
	printf("result: %s (threshold 1000 ms)\n", within_threshold ? "pass" : "fail");

	return within_threshold ? 0 : 1;
}
