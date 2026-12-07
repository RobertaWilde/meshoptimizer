// This file is part of meshoptimizer library; see meshoptimizer.h for version/license details
#include "meshoptimizer.h"

#include <assert.h>
#include <string.h>

// This work is based on:
// Fabian Giesen. Simple lossless index buffer compression & follow-up. 2013
// Conor Stokes. Vertex Cache Optimised Index Buffer Compression. 2014
namespace meshopt
{

const unsigned char kIndexHeader = 0xe0;
const unsigned char kSequenceHeader = 0xd0;
const unsigned char kIndexBlockHeader = 0xb0;

static int gEncodeIndexVersion = 1;
const int kDecodeIndexVersion = 1;
const int kDecodeIndexBlockVersion = 1;

const size_t kIndexBlockHeaderSize = 16;
const size_t kIndexBlockTableEntrySize = 16;
const size_t kIndexBlockDefaultSize = 256;

typedef unsigned int VertexFifo[16];
typedef unsigned int EdgeFifo[16][2];

static const unsigned char kCodeAuxEncodingTable[16] = {
    0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69,
    0, 0 // last two entries aren't used for encoding
};

static int rotateTriangle(unsigned int a, unsigned int b, unsigned int c, unsigned int next)
{
	(void)a;

	return (b == next) ? 1 : (c == next ? 2 : 0);
}

static int getEdgeFifo(EdgeFifo fifo, unsigned int a, unsigned int b, unsigned int c, size_t offset)
{
	unsigned long long ab = ((unsigned long long)a << 32) | b;
	unsigned long long bc = ((unsigned long long)b << 32) | c;
	unsigned long long ca = ((unsigned long long)c << 32) | a;

	for (int i = 0; i < 16; ++i)
	{
		size_t index = (offset - 1 - i) & 15;

		unsigned int e0 = fifo[index][0];
		unsigned int e1 = fifo[index][1];
		unsigned long long e = ((unsigned long long)e0 << 32) | e1;

		if (e == ab)
			return (i << 2) | 0;
		if (e == bc)
			return (i << 2) | 1;
		if (e == ca)
			return (i << 2) | 2;
	}

	return -1;
}

static void pushEdgeFifo(EdgeFifo fifo, unsigned int a, unsigned int b, size_t& offset)
{
	fifo[offset][0] = a;
	fifo[offset][1] = b;
	offset = (offset + 1) & 15;
}

static int getVertexFifo(VertexFifo fifo, unsigned int v, size_t offset)
{
	for (int i = 0; i < 16; ++i)
	{
		size_t index = (offset - 1 - i) & 15;

		if (fifo[index] == v)
			return i;
	}

	return -1;
}

static void pushVertexFifo(VertexFifo fifo, unsigned int v, size_t& offset, int cond = 1)
{
	fifo[offset] = v;
	offset = (offset + cond) & 15;
}

static void encodeVByte(unsigned char*& data, unsigned int v)
{
	// encode 32-bit value in up to 5 7-bit groups
	do
	{
		*data++ = (v & 127) | (v > 127 ? 128 : 0);
		v >>= 7;
	} while (v);
}

static unsigned int decodeVByte(const unsigned char*& data)
{
	unsigned char lead = *data++;

	// fast path: single byte
	if (lead < 128)
		return lead;

	// slow path: up to 4 extra bytes
	// note that this loop always terminates, which is important for malformed data
	unsigned int result = lead & 127;
	unsigned int shift = 7;

	for (int i = 0; i < 4; ++i)
	{
		unsigned char group = *data++;
		result |= unsigned(group & 127) << shift;
		shift += 7;

		if (group < 128)
			break;
	}

	return result;
}

static void encodeIndex(unsigned char*& data, unsigned int index, unsigned int last)
{
	unsigned int d = index - last;
	unsigned int v = (d << 1) ^ (int(d) >> 31);

	encodeVByte(data, v);
}

static unsigned int decodeIndex(const unsigned char*& data, unsigned int last)
{
	unsigned int v = decodeVByte(data);
	unsigned int d = (v >> 1) ^ -int(v & 1);

	return last + d;
}

static unsigned int readIndexBlockU16(const unsigned char* data)
{
	return unsigned(data[0]) | (unsigned(data[1]) << 8);
}

static unsigned int readIndexBlockU32(const unsigned char* data)
{
	return unsigned(data[0]) | (unsigned(data[1]) << 8) | (unsigned(data[2]) << 16) | (unsigned(data[3]) << 24);
}

static void writeIndexBlockU16(unsigned char* data, unsigned int value)
{
	data[0] = (unsigned char)(value & 0xff);
	data[1] = (unsigned char)((value >> 8) & 0xff);
}

static void writeIndexBlockU32(unsigned char* data, unsigned int value)
{
	data[0] = (unsigned char)(value & 0xff);
	data[1] = (unsigned char)((value >> 8) & 0xff);
	data[2] = (unsigned char)((value >> 16) & 0xff);
	data[3] = (unsigned char)((value >> 24) & 0xff);
}

static unsigned int getIndexBlockBits(unsigned int range)
{
	unsigned int bits = 0;

	while (range)
	{
		bits++;
		range >>= 1;
	}

	return bits;
}

static void writeIndexBlockBits(unsigned char*& data, unsigned long long& buffer, unsigned int& buffer_bits, unsigned int value, unsigned int bits)
{
	if (bits == 0)
		return;

	buffer |= unsigned long long(value) << buffer_bits;
	buffer_bits += bits;

	while (buffer_bits >= 8)
	{
		*data++ = (unsigned char)(buffer & 0xff);
		buffer >>= 8;
		buffer_bits -= 8;
	}
}

static void flushIndexBlockBits(unsigned char*& data, unsigned long long& buffer, unsigned int& buffer_bits)
{
	if (buffer_bits > 0)
	{
		*data++ = (unsigned char)(buffer & 0xff);
		buffer = 0;
		buffer_bits = 0;
	}
}

static unsigned int readIndexBlockBits(const unsigned char*& data, unsigned long long& buffer, unsigned int& buffer_bits, unsigned int bits)
{
	if (bits == 0)
		return 0;

	unsigned long long mask = (unsigned long long(1) << bits) - 1;

	while (buffer_bits < bits)
	{
		buffer |= unsigned long long(*data++) << buffer_bits;
		buffer_bits += 8;
	}

	unsigned int result = unsigned(buffer & mask);
	buffer >>= bits;
	buffer_bits -= bits;

	return result;
}

static unsigned int computeIndexBlockChecksum(const unsigned char* data, size_t size)
{
	unsigned int hash = 0x9e3779b9u;
	size_t i = 0;

	for (; i + 4 <= size; i += 4)
		hash = (hash ^ readIndexBlockU32(data + i)) * 0x85ebca6bu;

	for (; i < size; ++i)
		hash = (hash ^ data[i]) * 0x85ebca6bu;

	return hash;
}

static int getCodeAuxIndex(unsigned char v, const unsigned char* table)
{
	for (int i = 0; i < 16; ++i)
		if (table[i] == v)
			return i;

	return -1;
}

static void* writeTriangle(void* destination, size_t index_size, unsigned int a, unsigned int b, unsigned int c)
{
	if (index_size == 2)
	{
		unsigned short* tri = static_cast<unsigned short*>(destination);
		tri[0] = (unsigned short)(a);
		tri[1] = (unsigned short)(b);
		tri[2] = (unsigned short)(c);

		return tri + 3;
	}
	else
	{
		unsigned int* tri = static_cast<unsigned int*>(destination);
		tri[0] = a;
		tri[1] = b;
		tri[2] = c;

		return tri + 3;
	}
}

static int validateIndexBlockTable(meshopt_IndexBlock* table, size_t table_capacity, size_t* block_count_out, size_t* index_count_out, size_t* block_size_out, size_t* table_bytes_out, size_t* payload_bytes_out, const unsigned char* buffer, size_t buffer_size)
{
	if (buffer_size < kIndexBlockHeaderSize)
		return -2;

	if ((buffer[0] & 0xf0) != kIndexBlockHeader)
		return -1;

	int version = buffer[0] & 0x0f;
	if (version > kDecodeIndexBlockVersion)
		return -1;

	unsigned int block_size = readIndexBlockU16(buffer + 2);
	unsigned int index_count = readIndexBlockU32(buffer + 4);
	unsigned int block_count = readIndexBlockU32(buffer + 8);

	if (block_size == 0 || block_size > MESHOPT_INDEX_BLOCK_MAX)
		return -3;

	unsigned long long expected_blocks = index_count == 0 ? 0 : (unsigned long long(index_count) + block_size - 1) / block_size;

	if (expected_blocks != block_count)
		return -3;

	if (size_t(block_count) != block_count || block_count > (size_t(-1) - kIndexBlockHeaderSize) / kIndexBlockTableEntrySize)
		return -3;

	size_t table_bytes = size_t(block_count) * kIndexBlockTableEntrySize;

	if (buffer_size < kIndexBlockHeaderSize + table_bytes)
		return -2;

	unsigned long long total_bits = 0;
	size_t position = 0;

	for (size_t i = 0; i < block_count; ++i)
	{
		const unsigned char* entry = buffer + kIndexBlockHeaderSize + i * kIndexBlockTableEntrySize;

		unsigned int block = readIndexBlockU32(entry + 0);
		unsigned int base = readIndexBlockU32(entry + 4);
		unsigned int bits = readIndexBlockU32(entry + 8);
		unsigned int count = readIndexBlockU32(entry + 12);

		// blocks must be ordered and contiguous; the block field is the first index offset
		if (block != position)
			return -3;

		// a block must be non-empty, fit into the configured block size and stay within the index buffer
		if (count == 0 || count > block_size || count > MESHOPT_INDEX_BLOCK_MAX)
			return -3;

		unsigned long long remain = unsigned long long(index_count) - position;
		unsigned int expected_count = remain < block_size ? unsigned(remain) : block_size;

		if (count != expected_count)
			return -3;

		if (bits > 32)
			return -3;

		// the representable range must not overflow the 32-bit index space; for 32-bit blocks,
		// per-index reconstruction checks below reject overflowing deltas
		if (bits < 32)
		{
			unsigned int mask = (unsigned int(1) << bits) - 1;

			if (base > 0xffffffffu - mask)
				return -3;
		}

		if (table && i < table_capacity)
		{
			table[i].block = block;
			table[i].base = base;
			table[i].bits = bits;
			table[i].count = count;
		}

		total_bits += unsigned long long(bits) * count;
		position += count;
	}

	if (position != index_count)
		return -3;

	unsigned long long payload_size = (total_bits + 7) / 8;

	if (payload_size > size_t(-1) || table_bytes > size_t(-1) - kIndexBlockHeaderSize)
		return -2;

	size_t header_table_size = kIndexBlockHeaderSize + table_bytes;

	if (size_t(payload_size) > size_t(-1) - header_table_size)
		return -2;

	size_t expected_size = header_table_size + size_t(payload_size);

	if (buffer_size < expected_size)
		return -2;

	if (buffer_size > expected_size)
		return -3;

	const unsigned char* stream = buffer + kIndexBlockHeaderSize;
	size_t stream_size = table_bytes + size_t(payload_size);
	unsigned int checksum = computeIndexBlockChecksum(stream, stream_size);

	if (checksum != readIndexBlockU32(buffer + 12))
		return -3;

	*block_count_out = block_count;
	*index_count_out = index_count;
	*block_size_out = block_size;
	*table_bytes_out = table_bytes;
	*payload_bytes_out = size_t(payload_size);

	return 0;
}

} // namespace meshopt

size_t meshopt_encodeIndexBuffer(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count)
{
	using namespace meshopt;

	assert(index_count % 3 == 0);

	// the minimum valid encoding is header, 1 byte per triangle and a 16-byte codeaux table
	if (buffer_size < 1 + index_count / 3 + 16)
		return 0;

	int version = gEncodeIndexVersion;

	buffer[0] = (unsigned char)(kIndexHeader | version);

	EdgeFifo edgefifo;
	memset(edgefifo, -1, sizeof(edgefifo));

	VertexFifo vertexfifo;
	memset(vertexfifo, -1, sizeof(vertexfifo));

	size_t edgefifooffset = 0;
	size_t vertexfifooffset = 0;

	unsigned int next = 0;
	unsigned int last = 0;

	unsigned char* code = buffer + 1;
	unsigned char* data = code + index_count / 3;
	unsigned char* data_safe_end = buffer + buffer_size - 16;

	int fecmax = version >= 1 ? 13 : 15;

	static const int rotations[] = {0, 1, 2, 0, 1};

	// use static encoding table; it's possible to pack the result and then build an optimal table and repack
	// for now we keep it simple and use the table that has been generated based on symbol frequency on a training mesh set
	const unsigned char* codeaux_table = kCodeAuxEncodingTable;

	for (size_t i = 0; i < index_count; i += 3)
	{
		// make sure we have enough space to write a triangle
		// each triangle writes at most 16 bytes: 1b for codeaux and 5b for each free index
		// after this we can be sure we can write without extra bounds checks
		if (data > data_safe_end)
			return 0;

		int fer = getEdgeFifo(edgefifo, indices[i + 0], indices[i + 1], indices[i + 2], edgefifooffset);

		if (fer >= 0 && (fer >> 2) < 15)
		{
			// note: getEdgeFifo implicitly rotates triangles by matching a/b to existing edge
			const int* order = rotations + (fer & 3);

			unsigned int a = indices[i + order[0]], b = indices[i + order[1]], c = indices[i + order[2]];

			// encode edge index and vertex fifo index, next or free index
			int fe = fer >> 2;
			int fc = getVertexFifo(vertexfifo, c, vertexfifooffset);

			int fec = (fc >= 1 && fc < fecmax) ? fc : (c == next ? (next++, 0) : 15);

			if (fec == 15 && version >= 1)
			{
				// encode last-1 and last+1 to optimize strip-like sequences
				if (c + 1 == last)
					fec = 13, last = c;
				if (c == last + 1)
					fec = 14, last = c;
			}

			*code++ = (unsigned char)((fe << 4) | fec);

			// note that we need to update the last index since free indices are delta-encoded
			if (fec == 15)
				encodeIndex(data, c, last), last = c;

			// we only need to push third vertex since first two are likely already in the vertex fifo
			if (fec == 0 || fec >= fecmax)
				pushVertexFifo(vertexfifo, c, vertexfifooffset);

			// we only need to push two new edges to edge fifo since the third one is already there
			pushEdgeFifo(edgefifo, c, b, edgefifooffset);
			pushEdgeFifo(edgefifo, a, c, edgefifooffset);
		}
		else
		{
			int rotation = rotateTriangle(indices[i + 0], indices[i + 1], indices[i + 2], next);
			const int* order = rotations + rotation;

			unsigned int a = indices[i + order[0]], b = indices[i + order[1]], c = indices[i + order[2]];

			// if a/b/c are 0/1/2, we emit a reset code
			bool reset = false;

			if (a == 0 && b == 1 && c == 2 && next > 0 && version >= 1)
			{
				reset = true;
				next = 0;

				// reset vertex fifo to make sure we don't accidentally reference vertices from that in the future
				// this makes sure next continues to get incremented instead of being stuck
				memset(vertexfifo, -1, sizeof(vertexfifo));
			}

			int fb = getVertexFifo(vertexfifo, b, vertexfifooffset);
			int fc = getVertexFifo(vertexfifo, c, vertexfifooffset);

			// after rotation, a is almost always equal to next, so we don't waste bits on FIFO encoding for a
			// note: decoder implicitly assumes that if feb=fec=0, then fea=0 (reset code); this is enforced by rotation
			int fea = (a == next) ? (next++, 0) : 15;
			int feb = (fb >= 0 && fb < 14) ? fb + 1 : (b == next ? (next++, 0) : 15);
			int fec = (fc >= 0 && fc < 14) ? fc + 1 : (c == next ? (next++, 0) : 15);

			// we encode feb & fec in 4 bits using a table if possible, and as a full byte otherwise
			unsigned char codeaux = (unsigned char)((feb << 4) | fec);
			int codeauxindex = getCodeAuxIndex(codeaux, codeaux_table);

			// <14 encodes an index into codeaux table, 14 encodes fea=0, 15 encodes fea=15
			if (fea == 0 && codeauxindex >= 0 && codeauxindex < 14 && !reset)
			{
				*code++ = (unsigned char)((15 << 4) | codeauxindex);
			}
			else
			{
				*code++ = (unsigned char)((15 << 4) | 14 | fea);
				*data++ = codeaux;
			}

			// note that we need to update the last index since free indices are delta-encoded
			if (fea == 15)
				encodeIndex(data, a, last), last = a;

			if (feb == 15)
				encodeIndex(data, b, last), last = b;

			if (fec == 15)
				encodeIndex(data, c, last), last = c;

			// only push vertices that weren't already in fifo
			if (fea == 0 || fea == 15)
				pushVertexFifo(vertexfifo, a, vertexfifooffset);

			if (feb == 0 || feb == 15)
				pushVertexFifo(vertexfifo, b, vertexfifooffset);

			if (fec == 0 || fec == 15)
				pushVertexFifo(vertexfifo, c, vertexfifooffset);

			// all three edges aren't in the fifo; pushing all of them is important so that we can match them for later triangles
			pushEdgeFifo(edgefifo, b, a, edgefifooffset);
			pushEdgeFifo(edgefifo, c, b, edgefifooffset);
			pushEdgeFifo(edgefifo, a, c, edgefifooffset);
		}
	}

	// make sure we have enough space to write codeaux table
	if (data > data_safe_end)
		return 0;

	// add codeaux encoding table to the end of the stream; this is used for decoding codeaux *and* as padding
	// we need padding for decoding to be able to assume that each triangle is encoded as <= 16 bytes of extra data
	// this is enough space for aux byte + 5 bytes per varint index which is the absolute worst case for any input
	for (size_t i = 0; i < 16; ++i)
	{
		// decoder assumes that table entries never refer to separately encoded indices
		assert((codeaux_table[i] & 0xf) != 0xf && (codeaux_table[i] >> 4) != 0xf);

		*data++ = codeaux_table[i];
	}

	// since we encode restarts as codeaux without a table reference, we need to make sure 00 is encoded as a table reference
	assert(codeaux_table[0] == 0);

	assert(data >= buffer + index_count / 3 + 16);
	assert(data <= buffer + buffer_size);

	return data - buffer;
}

size_t meshopt_encodeIndexBufferBound(size_t index_count, size_t vertex_count)
{
	assert(index_count % 3 == 0);

	// compute number of bits required for each index
	unsigned int vertex_bits = 1;

	while (vertex_bits < 32 && vertex_count > size_t(1) << vertex_bits)
		vertex_bits++;

	// worst-case encoding is 2 header bytes + 3 varint-7 encoded index deltas
	unsigned int vertex_groups = (vertex_bits + 1 + 6) / 7;

	return 1 + (index_count / 3) * (2 + 3 * vertex_groups) + 16;
}

void meshopt_encodeIndexVersion(int version)
{
	assert(unsigned(version) <= unsigned(meshopt::kDecodeIndexVersion));

	meshopt::gEncodeIndexVersion = version;
}

int meshopt_decodeIndexVersion(const unsigned char* buffer, size_t buffer_size)
{
	if (buffer_size < 1)
		return -1;

	unsigned char header = buffer[0];

	if ((header & 0xf0) != meshopt::kIndexHeader && (header & 0xf0) != meshopt::kSequenceHeader && (header & 0xf0) != meshopt::kIndexBlockHeader)
		return -1;

	int version = header & 0x0f;
	int maxversion = (header & 0xf0) == meshopt::kIndexBlockHeader ? meshopt::kDecodeIndexBlockVersion : meshopt::kDecodeIndexVersion;
	if (version > maxversion)
		return -1;

	return version;
}

int meshopt_decodeIndexBuffer(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size)
{
	using namespace meshopt;

	assert(index_count % 3 == 0);
	assert(index_size == 2 || index_size == 4);

	// the minimum valid encoding is header, 1 byte per triangle and a 16-byte codeaux table
	if (buffer_size < 1 + index_count / 3 + 16)
		return -2;

	if ((buffer[0] & 0xf0) != kIndexHeader)
		return -1;

	int version = buffer[0] & 0x0f;
	if (version > kDecodeIndexVersion)
		return -1;

	EdgeFifo edgefifo;
	memset(edgefifo, -1, sizeof(edgefifo));

	VertexFifo vertexfifo;
	memset(vertexfifo, -1, sizeof(vertexfifo));

	size_t edgefifooffset = 0;
	size_t vertexfifooffset = 0;

	unsigned int next = 0;
	unsigned int last = 0;

	int fecmax = version >= 1 ? 13 : 15;

	// since we store 16-byte codeaux table at the end, triangle data has to begin before data_safe_end
	const unsigned char* code = buffer + 1;
	const unsigned char* code_end = code + index_count / 3;
	const unsigned char* data = code_end;

	// each triangle reads at most 16 bytes of data: 1b for codeaux and 5b for each free index
	const unsigned char* data_safe_end = buffer + buffer_size - 16;

	const unsigned char* codeaux_table = data_safe_end;

	while (code < code_end)
	{
		unsigned char codetri = *code++;

		if (codetri < 0xf0)
		{
			int fe = codetri >> 4;

			// fifo reads are wrapped around 16 entry buffer
			unsigned int a = edgefifo[(edgefifooffset - 1 - fe) & 15][0];
			unsigned int b = edgefifo[(edgefifooffset - 1 - fe) & 15][1];
			unsigned int c = 0;

			int fec = codetri & 15;

			// note: this is the most common path in the entire decoder
			// inside this if we try to stay branchless (by using cmov/etc.) since these aren't predictable
			if (fec < fecmax)
			{
				// fifo reads are wrapped around 16 entry buffer
				unsigned int cf = vertexfifo[(vertexfifooffset - 1 - fec) & 15];

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__aarch64__))
				// on clang, x86-cmov-conversion pass emits a branch since cf is a load from memory; asm barrier defeats this
				// this can be fixed with __builtin_unpredictable, but gcc doesn't support it and has a similar problem due to if-conversion
				// additionally, gcc can fuse a/b into one 64-bit load but use 32-bit edgefifo[] stores, which breaks load store forwarding
				__asm__("" : "+r"(a) : "r"(cf));
#endif

				c = (fec == 0) ? next : cf;

				int fec0 = fec == 0;
				next += fec0;

				// push vertex fifo must match the encoding step *exactly* otherwise the data will not be decoded correctly
				pushVertexFifo(vertexfifo, c, vertexfifooffset, fec0);
			}
			else
			{
				// make sure we have enough data to read for a triangle; this check covers worst case advance
				if (data > data_safe_end)
					return -2;

				// fec * 2 - 27 decodes 13, 14 into -1, 1
				// note that we need to update the last index since free indices are delta-encoded
				last = c = (fec != 15) ? last + (fec * 2 - 27) : decodeIndex(data, last);

				// push vertex/edge fifo must match the encoding step *exactly* otherwise the data will not be decoded correctly
				pushVertexFifo(vertexfifo, c, vertexfifooffset);
			}

			// push edge fifo must match the encoding step *exactly* otherwise the data will not be decoded correctly
			pushEdgeFifo(edgefifo, c, b, edgefifooffset);
			pushEdgeFifo(edgefifo, a, c, edgefifooffset);

			// output triangle
			destination = writeTriangle(destination, index_size, a, b, c);
		}
		else
		{
			// fast path: read codeaux from the table
			if (codetri < 0xfe)
			{
				unsigned char codeaux = codeaux_table[codetri & 15];

				// note: table can't contain feb/fec=15
				int feb = codeaux >> 4;
				int fec = codeaux & 15;

				// fifo reads are wrapped around 16 entry buffer
				// also note that we increment next for all three vertices before decoding indices - this matches encoder behavior
				unsigned int a = next++;

				unsigned int bf = vertexfifo[(vertexfifooffset - feb) & 15];
				unsigned int b = (feb == 0) ? next : bf;

				int feb0 = feb == 0;
				next += feb0;

				unsigned int cf = vertexfifo[(vertexfifooffset - fec) & 15];
				unsigned int c = (fec == 0) ? next : cf;

				int fec0 = fec == 0;
				next += fec0;

				// output triangle
				destination = writeTriangle(destination, index_size, a, b, c);

				// push vertex/edge fifo must match the encoding step *exactly* otherwise the data will not be decoded correctly
				pushVertexFifo(vertexfifo, a, vertexfifooffset);
				pushVertexFifo(vertexfifo, b, vertexfifooffset, feb0);
				pushVertexFifo(vertexfifo, c, vertexfifooffset, fec0);

				pushEdgeFifo(edgefifo, b, a, edgefifooffset);
				pushEdgeFifo(edgefifo, c, b, edgefifooffset);
				pushEdgeFifo(edgefifo, a, c, edgefifooffset);
			}
			else
			{
				// make sure we have enough data to read for a triangle; this check covers worst case advance
				if (data > data_safe_end)
					return -2;

				// slow path: read a full byte for codeaux instead of using a table lookup
				unsigned char codeaux = *data++;

				int fea = codetri == 0xfe ? 0 : 15;
				int feb = codeaux >> 4;
				int fec = codeaux & 15;

				// reset: codeaux is 0 but encoded as not-a-table
				if (codeaux == 0)
					next = 0;

				// fifo reads are wrapped around 16 entry buffer
				// also note that we increment next for all three vertices before decoding indices - this matches encoder behavior
				unsigned int a = (fea == 0) ? next++ : 0;
				unsigned int b = (feb == 0) ? next++ : vertexfifo[(vertexfifooffset - feb) & 15];
				unsigned int c = (fec == 0) ? next++ : vertexfifo[(vertexfifooffset - fec) & 15];

				// note that we need to update the last index since free indices are delta-encoded
				if (fea == 15)
					last = a = decodeIndex(data, last);

				if (feb == 15)
					last = b = decodeIndex(data, last);

				if (fec == 15)
					last = c = decodeIndex(data, last);

				// output triangle
				destination = writeTriangle(destination, index_size, a, b, c);

				// push vertex/edge fifo must match the encoding step *exactly* otherwise the data will not be decoded correctly
				pushVertexFifo(vertexfifo, a, vertexfifooffset);
				pushVertexFifo(vertexfifo, b, vertexfifooffset, (feb == 0) | (feb == 15));
				pushVertexFifo(vertexfifo, c, vertexfifooffset, (fec == 0) | (fec == 15));

				pushEdgeFifo(edgefifo, b, a, edgefifooffset);
				pushEdgeFifo(edgefifo, c, b, edgefifooffset);
				pushEdgeFifo(edgefifo, a, c, edgefifooffset);
			}
		}
	}

	// we should've read all data bytes and stopped at the boundary between data and codeaux table
	if (data != data_safe_end)
		return -3;

	return 0;
}

size_t meshopt_encodeIndexSequence(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count)
{
	using namespace meshopt;

	// the minimum valid encoding is header, 1 byte per index and a 4-byte tail
	if (buffer_size < 1 + index_count + 4)
		return 0;

	int version = gEncodeIndexVersion;

	buffer[0] = (unsigned char)(kSequenceHeader | version);

	unsigned int last[2] = {};
	unsigned int current = 0;

	unsigned char* data = buffer + 1;
	unsigned char* data_safe_end = buffer + buffer_size - 4;

	for (size_t i = 0; i < index_count; ++i)
	{
		// make sure we have enough data to write
		// each index writes at most 5 bytes of data; there's a 4 byte tail after data_safe_end
		// after this we can be sure we can write without extra bounds checks
		if (data >= data_safe_end)
			return 0;

		unsigned int index = indices[i];

		// this is a heuristic that switches between baselines when the delta grows too large
		// we want the encoded delta to fit into one byte (7 bits), but 2 bits are used for sign and baseline index
		// for now we immediately switch the baseline when delta grows too large - this can be adjusted arbitrarily
		int cd = int(index - last[current]);
		current ^= ((cd < 0 ? -cd : cd) >= 30);

		// encode delta from the last index
		unsigned int d = index - last[current];
		unsigned int v = (d << 1) ^ (int(d) >> 31);

		// note: low bit encodes the index of the last baseline which will be used for reconstruction
		encodeVByte(data, (v << 1) | current);

		// update last for the next iteration that uses it
		last[current] = index;
	}

	// make sure we have enough space to write tail
	if (data > data_safe_end)
		return 0;

	for (int k = 0; k < 4; ++k)
		*data++ = 0;

	return data - buffer;
}

size_t meshopt_encodeIndexSequenceBound(size_t index_count, size_t vertex_count)
{
	// compute number of bits required for each index
	unsigned int vertex_bits = 1;

	while (vertex_bits < 32 && vertex_count > size_t(1) << vertex_bits)
		vertex_bits++;

	// worst-case encoding is 1 varint-7 encoded index delta for a K bit value and an extra bit
	unsigned int vertex_groups = (vertex_bits + 1 + 1 + 6) / 7;

	return 1 + index_count * vertex_groups + 4;
}

int meshopt_decodeIndexSequence(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size)
{
	using namespace meshopt;

	// the minimum valid encoding is header, 1 byte per index and a 4-byte tail
	if (buffer_size < 1 + index_count + 4)
		return -2;

	if ((buffer[0] & 0xf0) != kSequenceHeader)
		return -1;

	int version = buffer[0] & 0x0f;
	if (version > kDecodeIndexVersion)
		return -1;

	const unsigned char* data = buffer + 1;
	const unsigned char* data_safe_end = buffer + buffer_size - 4;

	unsigned int last[2] = {};

	for (size_t i = 0; i < index_count; ++i)
	{
		// make sure we have enough data to read
		// each index reads at most 5 bytes of data; there's a 4 byte tail after data_safe_end
		// after this we can be sure we can read without extra bounds checks
		if (data >= data_safe_end)
			return -2;

		unsigned int v = decodeVByte(data);

		// decode the index of the last baseline
		unsigned int current = v & 1;
		v >>= 1;

		// reconstruct index as a delta
		unsigned int d = (v >> 1) ^ -int(v & 1);
		unsigned int index = last[current] + d;

		// update last for the next iteration that uses it
		last[current] = index;

		if (index_size == 2)
		{
			static_cast<unsigned short*>(destination)[i] = (unsigned short)(index);
		}
		else
		{
			static_cast<unsigned int*>(destination)[i] = index;
		}
	}

	// we should've read all data bytes and stopped at the boundary between data and tail
	if (data != data_safe_end)
		return -3;

	return 0;
}

size_t meshopt_encodeIndexBufferBlocksBound(size_t index_count, size_t block_size)
{
	using namespace meshopt;

	if (block_size == 0 || block_size > MESHOPT_INDEX_BLOCK_MAX || index_count > 0xffffffffu)
		return 0;

	size_t block_count = index_count == 0 ? 0 : (index_count + block_size - 1) / block_size;

	if (block_count > (size_t(-1) - kIndexBlockHeaderSize) / kIndexBlockTableEntrySize)
		return 0;

	size_t table_size = block_count * kIndexBlockTableEntrySize;

	// block values use at most 32 bits each; table entries are included in full
	if (index_count > (size_t(-1) - kIndexBlockHeaderSize - table_size) / 4)
		return 0;

	return kIndexBlockHeaderSize + table_size + index_count * 4;
}

size_t meshopt_encodeIndexBufferBlocks(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count, size_t block_size)
{
	using namespace meshopt;

	if (block_size == 0 || block_size > MESHOPT_INDEX_BLOCK_MAX || index_count > 0xffffffffu)
		return 0;

	if (buffer == NULL || (index_count > 0 && indices == NULL))
		return 0;

	size_t block_count = index_count == 0 ? 0 : (index_count + block_size - 1) / block_size;

	if (block_count > (size_t(-1) - kIndexBlockHeaderSize) / kIndexBlockTableEntrySize)
		return 0;

	size_t table_bytes = block_count * kIndexBlockTableEntrySize;

	if (buffer_size < kIndexBlockHeaderSize + table_bytes)
		return 0;

	if (buffer_size < kIndexBlockHeaderSize)
		return 0;

	unsigned long long total_bits = 0;
	size_t position = 0;

	for (size_t i = 0; i < block_count; ++i)
	{
		size_t remain = index_count - position;
		unsigned int count = remain < block_size ? unsigned(remain) : unsigned(block_size);

		unsigned int base = indices[position];
		unsigned int maximum = base;

		for (unsigned int j = 1; j < count; ++j)
		{
			unsigned int index = indices[position + j];

			if (index < base)
				base = index;
			if (index > maximum)
				maximum = index;
		}

		unsigned int bits = getIndexBlockBits(maximum - base);

		unsigned char* entry = buffer + kIndexBlockHeaderSize + i * kIndexBlockTableEntrySize;

		writeIndexBlockU32(entry + 0, unsigned(position));
		writeIndexBlockU32(entry + 4, base);
		writeIndexBlockU32(entry + 8, bits);
		writeIndexBlockU32(entry + 12, count);

		total_bits += unsigned long long(bits) * count;
		position += count;
	}

	size_t payload_bytes = size_t((total_bits + 7) / 8);

	if (payload_bytes > size_t(-1) - kIndexBlockHeaderSize - table_bytes)
		return 0;

	if (buffer_size < kIndexBlockHeaderSize + table_bytes + payload_bytes)
		return 0;

	unsigned char* data = buffer + kIndexBlockHeaderSize + table_bytes;
	unsigned long long bitbuffer = 0;
	unsigned int bitcount = 0;

	position = 0;

	for (size_t i = 0; i < block_count; ++i)
	{
		const unsigned char* entry = buffer + kIndexBlockHeaderSize + i * kIndexBlockTableEntrySize;

		unsigned int base = readIndexBlockU32(entry + 4);
		unsigned int bits = readIndexBlockU32(entry + 8);
		unsigned int count = readIndexBlockU32(entry + 12);

		for (unsigned int j = 0; j < count; ++j)
		{
			unsigned int delta = indices[position + j] - base;

			writeIndexBlockBits(data, bitbuffer, bitcount, delta, bits);
		}

		position += count;
	}

	flushIndexBlockBits(data, bitbuffer, bitcount);

	assert(data == buffer + kIndexBlockHeaderSize + table_bytes + payload_bytes);

	writeIndexBlockU16(buffer + 2, unsigned(block_size));
	writeIndexBlockU32(buffer + 4, unsigned(index_count));
	writeIndexBlockU32(buffer + 8, unsigned(block_count));
	writeIndexBlockU32(buffer + 12, computeIndexBlockChecksum(buffer + kIndexBlockHeaderSize, table_bytes + payload_bytes));

	buffer[0] = (unsigned char)(kIndexBlockHeader | kDecodeIndexBlockVersion);

	return kIndexBlockHeaderSize + table_bytes + payload_bytes;
}

size_t meshopt_encodeIndexBufferBaseBound(size_t index_count, size_t block_size)
{
	return meshopt_encodeIndexBufferBlocksBound(index_count, block_size);
}

size_t meshopt_encodeIndexBufferBase(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count, size_t block_size)
{
	return meshopt_encodeIndexBufferBlocks(buffer, buffer_size, indices, index_count, block_size);
}

size_t meshopt_encodeIndexBufferBlockBound(size_t index_count)
{
	using namespace meshopt;

	return meshopt_encodeIndexBufferBlocksBound(index_count, kIndexBlockDefaultSize);
}

size_t meshopt_encodeIndexBufferBlock(unsigned char* buffer, size_t buffer_size, const unsigned int* indices, size_t index_count)
{
	using namespace meshopt;

	return meshopt_encodeIndexBufferBlocks(buffer, buffer_size, indices, index_count, kIndexBlockDefaultSize);
}

size_t meshopt_decodeIndexBufferBlocksTable(struct meshopt_IndexBlock* table, size_t table_capacity, const unsigned char* buffer, size_t buffer_size)
{
	using namespace meshopt;

	size_t block_count = 0;
	size_t index_count = 0;
	size_t block_size = 0;
	size_t table_bytes = 0;
	size_t payload_bytes = 0;

	int result = validateIndexBlockTable(table, table_capacity, &block_count, &index_count, &block_size, &table_bytes, &payload_bytes, buffer, buffer_size);

	(void)index_count;
	(void)block_size;
	(void)table_bytes;
	(void)payload_bytes;

	return result == 0 ? block_count : 0;
}

int meshopt_decodeIndexBufferBlocks(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size)
{
	using namespace meshopt;

	assert(index_size == 2 || index_size == 4);

	size_t block_count = 0;
	size_t stored_index_count = 0;
	size_t block_size = 0;
	size_t table_bytes = 0;
	size_t payload_bytes = 0;

	int result = validateIndexBlockTable(NULL, 0, &block_count, &stored_index_count, &block_size, &table_bytes, &payload_bytes, buffer, buffer_size);

	if (result != 0)
		return result;

	// the requested index count must match the table; this catches mismatched call sites and
	// prevents writing more elements than the stream actually describes
	if (index_count != stored_index_count)
		return -3;

	if (index_count == 0)
		return 0;

	if (destination == NULL)
		return -3;

	const unsigned char* data = buffer + kIndexBlockHeaderSize + table_bytes;
	unsigned long long bitbuffer = 0;
	unsigned int bitcount = 0;

	size_t position = 0;

	for (size_t i = 0; i < block_count; ++i)
	{
		const unsigned char* entry = buffer + kIndexBlockHeaderSize + i * kIndexBlockTableEntrySize;

		unsigned int block = readIndexBlockU32(entry + 0);
		unsigned int base = readIndexBlockU32(entry + 4);
		unsigned int bits = readIndexBlockU32(entry + 8);
		unsigned int count = readIndexBlockU32(entry + 12);

		if (block != position)
			return -3;

		unsigned int block_min = 0xffffffffu;
		unsigned int block_max = 0;
		unsigned int base_limit = 0xffffffffu - base;

		for (unsigned int j = 0; j < count; ++j)
		{
			unsigned int delta = readIndexBlockBits(data, bitbuffer, bitcount, bits);

			// reject deltas that would wrap around the 32-bit index space when added to base
			if (delta > base_limit)
				return -3;

			unsigned int index = base + delta;

			if (index_size == 2 && index > 0xffffu)
				return -3;

			if (index < block_min)
				block_min = index;
			if (index > block_max)
				block_max = index;

			if (index_size == 2)
				static_cast<unsigned short*>(destination)[position + j] = (unsigned short)(index);
			else
				static_cast<unsigned int*>(destination)[position + j] = index;
		}

		// the stored base and bit width must describe the decoded block exactly; this is a
		// stronger consistency check than plain bounds validation and catches stale tables
		if (block_min != base || getIndexBlockBits(block_max - base) != bits)
			return -3;

		position += count;
	}

	// padding bits in the final byte must be zero
	if (bitcount > 0 && (bitbuffer & ((unsigned long long(1) << bitcount) - 1)) != 0)
		return -3;

	return 0;
}

int meshopt_decodeIndexBufferBase(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size)
{
	return meshopt_decodeIndexBufferBlocks(destination, index_count, index_size, buffer, buffer_size);
}

int meshopt_decodeIndexBufferBlock(void* destination, size_t index_count, size_t index_size, const unsigned char* buffer, size_t buffer_size)
{
	return meshopt_decodeIndexBufferBlocks(destination, index_count, index_size, buffer, buffer_size);
}
