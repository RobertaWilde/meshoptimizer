#include "../src/meshoptimizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <vector>

static double stripBenchNowMs()
{
	timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return double(now.tv_sec) * 1000.0 + double(now.tv_nsec) / 1000000.0;
}

int main(int argc, char** argv)
{
	const int width = 1000;
	const int height = 500;
	const size_t triangle_count = size_t(width) * size_t(height) * 2;
	const size_t vertex_count = size_t(width + 1) * size_t(height + 1);
	const int run_count = argc > 1 ? atoi(argv[1]) : 3;

	std::vector<unsigned int> indices(triangle_count * 3);
	size_t index_offset = 0;

	for (int y = 0; y < height; ++y)
	{
		for (int x = 0; x < width; ++x)
		{
			unsigned int a = static_cast<unsigned int>(y * (width + 1) + x);
			unsigned int b = a + 1;
			unsigned int c = a + static_cast<unsigned int>(width + 1);
			unsigned int d = c + 1;

			if ((x + y) & 1)
			{
				indices[index_offset++] = a;
				indices[index_offset++] = c;
				indices[index_offset++] = b;
				indices[index_offset++] = b;
				indices[index_offset++] = c;
				indices[index_offset++] = d;
			}
			else
			{
				indices[index_offset++] = a;
				indices[index_offset++] = b;
				indices[index_offset++] = c;
				indices[index_offset++] = b;
				indices[index_offset++] = d;
				indices[index_offset++] = c;
			}
		}
	}

	std::vector<unsigned int> strip(meshopt_stripifyBound(indices.size()));
	std::vector<meshopt_StripSegment> segments(triangle_count);
	std::vector<meshopt_StripRestartPoint> restart_points(triangle_count);
	std::vector<unsigned char> covered_triangles(triangle_count);
	std::vector<unsigned char> fill_triangle_flags(meshopt_stripifyBound(indices.size()));

	meshopt_StripifyReport report;
	memset(&report, 0, sizeof(report));
	report.struct_size = sizeof(report);
	report.segments = segments.data();
	report.segment_capacity = segments.size();
	report.restart_points = restart_points.data();
	report.restart_point_capacity = restart_points.size();
	report.covered_triangles = covered_triangles.data();
	report.covered_triangle_capacity = covered_triangles.size();
	report.fill_triangle_flags = fill_triangle_flags.data();
	report.fill_triangle_capacity = fill_triangle_flags.size();

	double best_ms = 1e9;
	double total_ms = 0.0;
	size_t strip_count = 0;

	for (int run = 0; run < run_count; ++run)
	{
		double start = stripBenchNowMs();
		strip_count = meshopt_stripifyWithReport(
		    strip.data(), indices.data(), indices.size(), vertex_count, ~0u, MESHOPT_STRIP_RESTART_CONNECTIVITY, &report);
		double elapsed = stripBenchNowMs() - start;

		if (!report.coverage_valid || report.validation_status != MESHOPT_STRIP_VALIDATION_OK || !report.report_complete)
		{
			printf("stripbench: coverage validation failed status=%d valid=%d complete=%d\n",
			    report.validation_status, report.coverage_valid, report.report_complete);
			return 2;
		}

		best_ms = std::min(best_ms, elapsed);
		total_ms += elapsed;

		printf("run %d: %.3f ms, strip indices=%zu, segments=%zu, restart points=%zu, fill triangles=%zu, covered=%zu\n",
		    run + 1, elapsed, strip_count, report.segment_count, report.restart_point_count,
		    report.degenerate_fill_count, report.covered_triangle_count);
	}

	std::vector<unsigned int> legacy_strip(meshopt_stripifyBound(indices.size()));
	double legacy_start = stripBenchNowMs();
	size_t legacy_count = meshopt_stripify(legacy_strip.data(), indices.data(), indices.size(), vertex_count, ~0u);
	double legacy_ms = stripBenchNowMs() - legacy_start;

	printf("triangles=%zu vertices=%zu\n", triangle_count, vertex_count);
	printf("tracked best=%.3f ms avg=%.3f ms (limit 800 ms); legacy=%.3f ms indices=%zu\n",
	    best_ms, total_ms / double(run_count), legacy_ms, legacy_count);

	return best_ms <= 800.0 ? 0 : 1;
}
