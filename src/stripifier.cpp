// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details
#include "meshoptimizer.h"

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

// This work is based on:
// Francine Evans, Steven Skiena and Amitabh Varshney. Optimizing Triangle Strips for Fast Rendering. 1996
// Hugues Hoppe. Optimization of Mesh Locality for Transparent Vertex Caching. 1999
namespace meshopt
{

static unsigned int findStripFirst(const unsigned int buffer[][3], unsigned int buffer_size, const unsigned char* valence, const unsigned int hint[3])
{
	unsigned int index = 0;
	unsigned int iv = ~0u;

	for (size_t i = 0; i < buffer_size; ++i)
	{
		if (buffer[i][0] == hint[0] && buffer[i][1] == hint[1] && buffer[i][2] == hint[2])
			return unsigned(i);

		unsigned char va = valence[buffer[i][0]], vb = valence[buffer[i][1]], vc = valence[buffer[i][2]];
		unsigned int v = (va < vb && va < vc) ? va : (vb < vc ? vb : vc);

		if (v < iv)
		{
			index = unsigned(i);
			iv = v;
		}
	}

	return index;
}

static int findStripNext(const unsigned int buffer[][3], unsigned int buffer_size, unsigned int e0, unsigned int e1)
{
	unsigned long long e = ((unsigned long long)e0 << 32) | e1;

	for (size_t i = 0; i < buffer_size; ++i)
	{
		unsigned int a = buffer[i][0], b = buffer[i][1], c = buffer[i][2];

		unsigned long long ab = ((unsigned long long)a << 32) | b;
		unsigned long long bc = ((unsigned long long)b << 32) | c;
		unsigned long long ca = ((unsigned long long)c << 32) | a;

		if (e == ab)
			return (int(i) << 2) | 2;
		else if (e == bc)
			return (int(i) << 2) | 0;
		else if (e == ca)
			return (int(i) << 2) | 1;
	}

	return -1;
}

static unsigned int countSharedVertices(const unsigned int* tri, const unsigned char* valence)
{
	unsigned char va = valence[tri[0]], vb = valence[tri[1]], vc = valence[tri[2]];

	return (va > 1) + (vb > 1) + (vc > 1);
}

struct StripCoverageTable
{
	meshopt_Allocator allocator;
	unsigned int* keys;
	size_t* counts;
	unsigned char* used;
	size_t mask;

	StripCoverageTable(size_t capacity)
	    : keys(NULL)
	    , counts(NULL)
	    , used(NULL)
	    , mask(capacity - 1)
	{
		keys = allocator.allocate<unsigned int>(capacity * 3);
		counts = allocator.allocate<size_t>(capacity);
		used = allocator.allocate<unsigned char>(capacity);

		memset(keys, 0, capacity * 3 * sizeof(unsigned int));
		memset(counts, 0, capacity * sizeof(size_t));
		memset(used, 0, capacity);
	}
};

static size_t stripCoverageHash(const unsigned int* triangle, size_t mask)
{
	uint64_t hash = 0xcbf29ce484222325ULL;

	for (int i = 0; i < 3; ++i)
	{
		hash ^= triangle[i] + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
		hash *= 0x100000001b3ULL;
	}

	return static_cast<size_t>((hash ^ (hash >> 32)) & mask);
}

static void stripCanonicalTriangle(const unsigned int* triangle, unsigned int* canonical)
{
	unsigned int a = triangle[0], b = triangle[1], c = triangle[2];

	if (a <= b && a <= c)
	{
		canonical[0] = a;
		canonical[1] = b;
		canonical[2] = c;
	}
	else if (b <= a && b <= c)
	{
		canonical[0] = b;
		canonical[1] = c;
		canonical[2] = a;
	}
	else
	{
		canonical[0] = c;
		canonical[1] = a;
		canonical[2] = b;
	}
}

static void stripCoverageInsert(StripCoverageTable& table, const unsigned int* key)
{
	size_t position = stripCoverageHash(key, table.mask);

	while (table.used[position] && memcmp(table.keys + position * 3, key, 3 * sizeof(unsigned int)) != 0)
		position = (position + 1) & table.mask;

	if (!table.used[position])
	{
		table.used[position] = 1;
		memcpy(table.keys + position * 3, key, 3 * sizeof(unsigned int));
		table.counts[position] = 0;
	}

	table.counts[position]++;
}

static bool stripCoverageConsume(StripCoverageTable& table, const unsigned int* key)
{
	size_t position = stripCoverageHash(key, table.mask);

	while (table.used[position] && memcmp(table.keys + position * 3, key, 3 * sizeof(unsigned int)) != 0)
		position = (position + 1) & table.mask;

	if (!table.used[position] || table.counts[position] == 0)
		return false;

	table.counts[position]--;
	return true;
}

static int analyzeStripCoverage(const unsigned int* indices, size_t index_count, size_t vertex_count, const unsigned int* strip, size_t strip_count, unsigned int restart_marker, meshopt_StripifyReport* report)
{
	if (index_count % 3 != 0)
		return MESHOPT_STRIP_VALIDATION_INVALID_ARGUMENT;

	const size_t triangle_count = index_count / 3;

	size_t table_capacity = 1;
	while (table_capacity < triangle_count * 2 + 1)
	{
		if (table_capacity > ~size_t(0) / 2)
			return MESHOPT_STRIP_VALIDATION_INVALID_ARGUMENT;
		table_capacity <<= 1;
	}

	StripCoverageTable table(table_capacity);

	size_t renderable_triangle_count = 0;
	size_t source_degenerate_count = 0;

	for (size_t triangle = 0; triangle < triangle_count; ++triangle)
	{
		const unsigned int* source = indices + triangle * 3;

		if (source[0] == source[1] || source[0] == source[2] || source[1] == source[2])
		{
			source_degenerate_count++;
			continue;
		}

		unsigned int canonical[3];
		stripCanonicalTriangle(source, canonical);
		stripCoverageInsert(table, canonical);
		renderable_triangle_count++;
	}

	size_t degenerate_fill_count = 0;
	size_t decoded_triangle_count = 0;
	size_t extra_triangle_count = 0;
	int status = MESHOPT_STRIP_VALIDATION_OK;

	size_t segment_begin = 0;

	for (size_t i = 0; i < strip_count; ++i)
	{
		unsigned int value = strip[i];

		if (restart_marker != 0 && value == restart_marker)
		{
			segment_begin = i + 1;
			continue;
		}

		if (vertex_count != 0 && value >= vertex_count)
			status = MESHOPT_STRIP_VALIDATION_INDEX_OUT_OF_RANGE;

		if (i < segment_begin + 2)
			continue;

		const size_t window_start = i - 2;
		unsigned int a = strip[window_start];
		unsigned int b = strip[window_start + 1];
		unsigned int c = strip[i];

		if (a == b || a == c || b == c)
		{
			degenerate_fill_count++;

			if (report && report->fill_triangle_flags && window_start < report->fill_triangle_capacity)
				report->fill_triangle_flags[window_start] = 1;
		}
		else
		{
			decoded_triangle_count++;

			if ((i - segment_begin) & 1)
			{
				unsigned int swapped = a;
				a = b;
				b = swapped;
			}

			unsigned int decoded_triangle[3] = {a, b, c};
			unsigned int canonical[3];
			stripCanonicalTriangle(decoded_triangle, canonical);

			if (!stripCoverageConsume(table, canonical))
				extra_triangle_count++;
		}
	}

	size_t missing_triangle_count = 0;
	for (size_t i = 0; i < table_capacity; ++i)
	{
		if (table.used[i])
			missing_triangle_count += table.counts[i];
	}

	if (report)
	{
		report->degenerate_fill_count = degenerate_fill_count;
		report->source_degenerate_count = source_degenerate_count;
	}

	if (status != MESHOPT_STRIP_VALIDATION_OK)
		return status;

	if (missing_triangle_count != 0 || extra_triangle_count != 0 || decoded_triangle_count != renderable_triangle_count)
		return MESHOPT_STRIP_VALIDATION_COVERAGE_MISMATCH;

	return MESHOPT_STRIP_VALIDATION_OK;
}

struct StripReportTrace
{
	meshopt_StripifyReport* report;
	size_t segment_count;
	size_t restart_point_count;
	size_t fill_index_count;
	size_t covered_triangle_count;
	size_t current_segment;
	size_t current_segment_offset;
	size_t current_segment_triangles;
	bool has_segment;

	explicit StripReportTrace(meshopt_StripifyReport* report_)
	    : report(report_)
	    , segment_count(0)
	    , restart_point_count(0)
	    , fill_index_count(0)
	    , covered_triangle_count(0)
	    , current_segment(0)
	    , current_segment_offset(0)
	    , current_segment_triangles(0)
	    , has_segment(false)
	{
	}

	void beginSegment(size_t output_offset)
	{
		current_segment = segment_count++;
		current_segment_offset = output_offset;
		current_segment_triangles = 1;
		has_segment = true;

		if (report && report->segments && current_segment < report->segment_capacity)
		{
			meshopt_StripSegment segment = {output_offset, 0, 1};
			report->segments[current_segment] = segment;
		}
	}

	void finishSegment(size_t output_size)
	{
		if (!has_segment)
			return;

		if (report && report->segments && current_segment < report->segment_capacity)
		{
			report->segments[current_segment].output_count = output_size - current_segment_offset;
			report->segments[current_segment].triangle_count = current_segment_triangles;
		}
	}

	void addRestartPoint(const meshopt_StripRestartPoint& point)
	{
		if (report && report->restart_points && restart_point_count < report->restart_point_capacity)
			report->restart_points[restart_point_count] = point;

		restart_point_count++;
	}

	void markCoveredTriangle(unsigned int triangle_id, size_t triangle_count)
	{
		covered_triangle_count++;

		if (report && report->covered_triangles && triangle_id < report->covered_triangle_capacity && triangle_id < triangle_count)
			report->covered_triangles[triangle_id] = 1;
	}

	void noteContinuationTriangle()
	{
		current_segment_triangles++;
	}

	void addFillIndices(size_t count)
	{
		fill_index_count += count;
	}
};

} // namespace meshopt

size_t meshopt_stripify(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, unsigned int restart_index)
{
	return meshopt_stripifyWithReport(destination, indices, index_count, vertex_count, restart_index,
	    restart_index != 0 ? MESHOPT_STRIP_RESTART_INDEX : MESHOPT_STRIP_RESTART_NONE, NULL);
}

size_t meshopt_stripifyWithReport(unsigned int* destination, const unsigned int* indices, size_t index_count, size_t vertex_count, unsigned int restart_index, unsigned int restart_mode, meshopt_StripifyReport* report)
{
	assert(destination != indices);
	assert(index_count % 3 == 0);

	using namespace meshopt;

	if (index_count % 3 != 0)
	{
		if (report)
		{
			report->coverage_valid = 0;
			report->validation_status = MESHOPT_STRIP_VALIDATION_INVALID_ARGUMENT;
		}
		return 0;
	}

	const size_t triangle_count = index_count / 3;
	unsigned int effective_restart = restart_index;

	if (restart_mode == MESHOPT_STRIP_RESTART_NONE)
		effective_restart = 0;
	else if (restart_mode > MESHOPT_STRIP_RESTART_CONNECTIVITY)
		restart_mode = MESHOPT_STRIP_RESTART_CONNECTIVITY;

	if (report)
	{
		if (report->struct_size == 0)
			report->struct_size = sizeof(meshopt_StripifyReport);

		report->restart_mode = restart_mode;
		report->restart_index = effective_restart;
		report->segment_count = 0;
		report->restart_point_count = 0;
		report->degenerate_fill_count = 0;
		report->fill_index_count = 0;
		report->triangle_count = triangle_count;
		report->covered_triangle_count = 0;
		report->source_degenerate_count = 0;
		report->coverage_valid = 0;
		report->validation_status = MESHOPT_STRIP_VALIDATION_OK;
		report->report_complete = 0;

		if (report->covered_triangles && report->covered_triangle_capacity >= triangle_count)
			memset(report->covered_triangles, 0, triangle_count);

		if (report->fill_triangle_flags && report->fill_triangle_capacity != 0)
			memset(report->fill_triangle_flags, 0, report->fill_triangle_capacity);
	}

	StripReportTrace trace(report);

	meshopt_Allocator allocator;

	const size_t buffer_capacity = 12;

	unsigned int buffer[buffer_capacity][3] = {};
	unsigned int buffer_triangle[buffer_capacity] = {};
	unsigned int buffer_size = 0;

	size_t index_offset = 0;

	unsigned int strip[2] = {};
	unsigned int parity = 0;

	size_t strip_size = 0;

	// compute vertex valence; this is used to prioritize starting and continuation triangles for strips
	// note: we use 8-bit counters for performance; for outlier vertices the valence is incorrect but that just affects the heuristics
	unsigned char* valence = allocator.allocate<unsigned char>(vertex_count);
	memset(valence, 0, vertex_count);

	for (size_t i = 0; i < index_count; ++i)
	{
		unsigned int index = indices[i];
		assert(index < vertex_count);

		valence[index]++;
	}

	int next = -1;
	unsigned int skipped[3] = {};

	while (buffer_size > 0 || index_offset < index_count)
	{
		assert(next < 0 || (size_t(next >> 2) < buffer_size && (next & 3) < 3));

		// fill triangle buffer
		while (buffer_size < buffer_capacity && index_offset < index_count)
		{
			buffer[buffer_size][0] = indices[index_offset + 0];
			buffer[buffer_size][1] = indices[index_offset + 1];
			buffer[buffer_size][2] = indices[index_offset + 2];
			buffer_triangle[buffer_size] = static_cast<unsigned int>(index_offset / 3);

			buffer_size++;
			index_offset += 3;
		}

		assert(buffer_size > 0);

		if (next >= 0)
		{
			unsigned int i = next >> 2;
			unsigned int triangle_id = buffer_triangle[i];
			unsigned int a = buffer[i][0], b = buffer[i][1], c = buffer[i][2];
			unsigned int v = buffer[i][next & 3];

			// ordered removal from the buffer
			memmove(buffer[i], buffer[i + 1], (buffer_size - i - 1) * sizeof(buffer[0]));
			memmove(&buffer_triangle[i], &buffer_triangle[i + 1], (buffer_size - i - 1) * sizeof(buffer_triangle[0]));
			buffer_size--;

			// update vertex valences for strip start/next heuristic
			valence[a]--;
			valence[b]--;
			valence[c]--;

			trace.markCoveredTriangle(triangle_id, triangle_count);
			trace.noteContinuationTriangle();

			// find next triangle (note that edge order flips on every iteration)
			// in some cases we need to perform a swap to pick a different outgoing triangle edge
			// for [a b c], the default strip edge is [b c], but we might want to use [a c]
			// note: we skip the search if the older strip vertex has no live triangles left for performance
			int cont = valence[strip[1]] ? findStripNext(buffer, buffer_size, parity ? strip[1] : v, parity ? v : strip[1]) : -1;
			int swap = valence[strip[0]] ? findStripNext(buffer, buffer_size, parity ? v : strip[0], parity ? strip[0] : v) : -1;

			// when both edges have a neighbor, pick triangle with fewer neighbors to avoid future dead-ends
			// this is locally sub-optimal (we spend one extra index to swap) but creates a smaller output in the end
			if (cont >= 0 && swap >= 0)
			{
				bool use_swap = countSharedVertices(buffer[swap >> 2], valence) < countSharedVertices(buffer[cont >> 2], valence);

				// remember the triangle we didn't pick for a future strip restart
				memcpy(skipped, buffer[(use_swap ? cont : swap) >> 2], sizeof(skipped));
				cont = use_swap ? -1 : cont;
			}

			if (cont < 0 && swap >= 0)
			{
				// [a b c] => [a b a c]
				destination[strip_size++] = strip[0];
				destination[strip_size++] = v;
				trace.addFillIndices(1);

				// next strip has same winding
				// ? a b => b a v
				strip[1] = v;

				next = swap;
			}
			else
			{
				// emit the next vertex in the strip
				destination[strip_size++] = v;

				// next strip has flipped winding
				strip[0] = strip[1];
				strip[1] = v;
				parity ^= 1;

				next = cont;
			}
		}
		else
		{
			// if we didn't find anything, we need to find the next new triangle
			// we use a heuristic to maximize the strip length
			unsigned int i = findStripFirst(buffer, buffer_size, valence, skipped);
			unsigned int triangle_id = buffer_triangle[i];
			unsigned int a = buffer[i][0], b = buffer[i][1], c = buffer[i][2];

			// ordered removal from the buffer
			memmove(buffer[i], buffer[i + 1], (buffer_size - i - 1) * sizeof(buffer[0]));
			memmove(&buffer_triangle[i], &buffer_triangle[i + 1], (buffer_size - i - 1) * sizeof(buffer_triangle[0]));
			buffer_size--;

			// update vertex valences for strip start/next heuristic
			valence[a]--;
			valence[b]--;
			valence[c]--;
			trace.markCoveredTriangle(triangle_id, triangle_count);

			// we need to pre-rotate the triangle so that we will find a match in the existing buffer on the next iteration
			int ea = findStripNext(buffer, buffer_size, c, b);
			int eb = findStripNext(buffer, buffer_size, a, c);
			int ec = findStripNext(buffer, buffer_size, b, a);

			// in some cases we can have several matching edges; since we can pick any edge, we pick the one with the smallest
			// triangle index in the buffer. this reduces the effect of stripification on ACMR and additionally - for unclear
			// reasons - slightly improves the stripification efficiency
			int mine = INT_MAX;
			mine = (ea >= 0 && mine > ea) ? ea : mine;
			mine = (eb >= 0 && mine > eb) ? eb : mine;
			mine = (ec >= 0 && mine > ec) ? ec : mine;

			if (ea == mine)
			{
				// keep abc
				next = ea;
			}
			else if (eb == mine)
			{
				// abc -> bca
				unsigned int t = a;
				a = b, b = c, c = t;

				next = eb;
			}
			else if (ec == mine)
			{
				// abc -> cab
				unsigned int t = c;
				c = b, b = a, a = t;

				next = ec;
			}

			if (effective_restart)
			{
				if (strip_size)
				{
					trace.finishSegment(strip_size);

					meshopt_StripRestartPoint restart_point = {};
					restart_point.output_offset = strip_size;
					restart_point.previous_segment = trace.current_segment;
					restart_point.next_segment = trace.segment_count;
					restart_point.restart_index = effective_restart;
					restart_point.kind = MESHOPT_STRIP_RESTART_KIND_INDEX;
					restart_point.previous_pair[0] = strip[0];
					restart_point.previous_pair[1] = strip[1];
					restart_point.next_pair[0] = a;
					restart_point.next_pair[1] = b;
					trace.addRestartPoint(restart_point);

					destination[strip_size++] = effective_restart;
				}

				const size_t segment_offset = strip_size;
				destination[strip_size++] = a;
				destination[strip_size++] = b;
				destination[strip_size++] = c;
				trace.beginSegment(segment_offset);

				// new strip always starts with the same edge winding
				strip[0] = b;
				strip[1] = c;
				parity = 1;
			}
			else
			{
				unsigned int e0 = parity ? c : b;
				unsigned int e1 = parity ? b : c;

				if (strip_size)
				{
					trace.finishSegment(strip_size);

					meshopt_StripRestartPoint restart_point = {};
					restart_point.output_offset = strip_size;
					restart_point.previous_segment = trace.current_segment;
					restart_point.next_segment = trace.segment_count;
					restart_point.restart_index = 0;
					restart_point.kind = MESHOPT_STRIP_RESTART_KIND_DEGENERATE;
					restart_point.previous_pair[0] = strip[0];
					restart_point.previous_pair[1] = strip[1];
					restart_point.next_pair[0] = a;
					restart_point.next_pair[1] = e0;
					trace.addRestartPoint(restart_point);

					// connect last strip using degenerate triangles
					destination[strip_size++] = strip[1];
					destination[strip_size++] = a;
					trace.addFillIndices(2);
				}

				const size_t segment_offset = strip_size;
				destination[strip_size++] = a;
				destination[strip_size++] = e0;
				destination[strip_size++] = e1;
				trace.beginSegment(segment_offset);

				strip[0] = e0;
				strip[1] = e1;
				parity ^= 1;
			}
		}
	}

	trace.finishSegment(strip_size);

	if (report)
	{
		report->segment_count = trace.segment_count;
		report->restart_point_count = trace.restart_point_count;
		report->fill_index_count = trace.fill_index_count;
		report->covered_triangle_count = trace.covered_triangle_count;

		const int validation_status = meshopt::analyzeStripCoverage(
		    indices, index_count, vertex_count, destination, strip_size, effective_restart, report);

		const bool segments_complete = report->segments != NULL && report->segment_capacity >= trace.segment_count;
		const bool restart_points_complete = report->restart_points != NULL && report->restart_point_capacity >= trace.restart_point_count;
		const bool fill_flags_complete = report->fill_triangle_flags != NULL && report->fill_triangle_capacity >= strip_size;
		const bool covered_complete = report->covered_triangles != NULL && report->covered_triangle_capacity >= triangle_count;

		report->report_complete = (segments_complete && restart_points_complete && fill_flags_complete && covered_complete) ? 1 : 0;
		report->coverage_valid = (validation_status == MESHOPT_STRIP_VALIDATION_OK && trace.covered_triangle_count == triangle_count) ? 1 : 0;
		report->validation_status = validation_status;
	}

	return strip_size;
}

int meshopt_validateStripify(const unsigned int* indices, size_t index_count, size_t vertex_count, const unsigned int* strip, size_t strip_count, unsigned int restart_index)
{
	return meshopt::analyzeStripCoverage(indices, index_count, vertex_count, strip, strip_count, restart_index, NULL);
}

size_t meshopt_stripifyBound(size_t index_count)
{
	assert(index_count % 3 == 0);

	// worst case without restarts is 2 degenerate indices and 3 indices per triangle
	// worst case with restarts is 1 restart index and 3 indices per triangle
	return (index_count / 3) * 5;
}

size_t meshopt_unstripify(unsigned int* destination, const unsigned int* indices, size_t index_count, unsigned int restart_index)
{
	assert(destination != indices);

	size_t offset = 0;
	size_t start = 0;

	for (size_t i = 0; i < index_count; ++i)
	{
		if (restart_index && indices[i] == restart_index)
		{
			start = i + 1;
		}
		else if (i - start >= 2)
		{
			unsigned int a = indices[i - 2], b = indices[i - 1], c = indices[i];

			// flip winding for odd triangles
			if ((i - start) & 1)
			{
				unsigned int t = a;
				a = b, b = t;
			}

			// although we use restart indices, strip swaps still produce degenerate triangles, so skip them
			if (a != b && a != c && b != c)
			{
				destination[offset + 0] = a;
				destination[offset + 1] = b;
				destination[offset + 2] = c;
				offset += 3;
			}
		}
	}

	return offset;
}

size_t meshopt_unstripifyBound(size_t index_count)
{
	assert(index_count == 0 || index_count >= 3);

	return (index_count == 0) ? 0 : (index_count - 2) * 3;
}
