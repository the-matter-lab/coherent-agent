// Independent reader/executor for the compiler's flat OpenQASM 3 subset.
// Each uint64_t is 64 independent computational-basis test lanes, not amplitudes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

// The inverse tape stores indices compactly; the model uses millions of wires.
struct Gate { uint32_t a, b, target, arity; };
static_assert(sizeof(Gate) == 16);

static std::vector<uint64_t> read_words(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open bitplane file");
    auto size = f.tellg();
    if (size < 0 || size % 8) throw std::runtime_error("Malformed bitplane file");
    std::vector<uint64_t> result(size / 8);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(result.data()), size);
    if (!f) throw std::runtime_error("Cannot read bitplanes");
    return result;
}

static void apply(std::vector<uint64_t>& q, const Gate& g, uint64_t mask) {
    if (g.arity == 1) q[g.target] ^= mask;
    else if (g.arity == 2) q[g.target] ^= q[g.a];
    else q[g.target] ^= q[g.a] & q[g.b];
}

static uint64_t wire(const char*& cursor) {
    if (*cursor++ != 'q' || *cursor++ != '[') throw std::runtime_error("Expected qubit operand");
    if (*cursor < '0' || *cursor > '9') throw std::runtime_error("Expected unsigned wire index");
    uint64_t value = 0;
    do {
        unsigned digit = unsigned(*cursor++ - '0');
        if (value > (UINT64_MAX - digit) / 10) throw std::runtime_error("Wire index overflow");
        value = value * 10 + digit;
    } while (*cursor >= '0' && *cursor <= '9');
    if (*cursor++ != ']') throw std::runtime_error("Expected closing bracket");
    return value;
}

static void comma(const char*& cursor) {
    if (*cursor++ != ',' || *cursor++ != ' ') throw std::runtime_error("Expected operand separator");
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: verifier circuit.qasm initial.bin expected.bin lanes");
        auto initial = read_words(argv[2]), expected = read_words(argv[3]);
        unsigned lanes = std::stoul(argv[4]);
        if (!lanes || lanes > 64) throw std::runtime_error("Require 1..64 lanes");
        uint64_t mask = lanes == 64 ? UINT64_MAX : (uint64_t(1) << lanes) - 1;
        gzFile source = gzopen(argv[1], "rb"); // zlib also reads uncompressed files
        if (!source) throw std::runtime_error("Cannot open QASM");
        auto getline_source = [&](std::string& out) {
            char buffer[512];
            if (!gzgets(source, buffer, sizeof(buffer))) return false;
            out = buffer;
            if (out.empty() || out.back() != '\n') throw std::runtime_error("Incomplete/overlong QASM line");
            out.pop_back();
            return true;
        };
        std::string line;
        if (!getline_source(line) || line != "OPENQASM 3.0;") throw std::runtime_error("Expected OpenQASM 3 header");
        if (!getline_source(line) || line != "include \"stdgates.inc\";") throw std::runtime_error("Expected standard gates");
        unsigned long long count = 0; int used = 0;
        if (!getline_source(line) || std::sscanf(line.c_str(), "qubit[%llu] q;%n", &count, &used) != 1 || used != int(line.size()))
            throw std::runtime_error("Invalid qubit declaration");
        if (count > UINT32_MAX) throw std::runtime_error("Verifier supports at most 2^32-1 qubits");
        if (expected.size() > count || initial.size() > expected.size()) throw std::runtime_error("Bitplane size mismatch");
        std::vector<uint64_t> q(count, 0);
        std::copy(initial.begin(), initial.end(), q.begin());
        FILE* tape = std::tmpfile();
        if (!tape) throw std::runtime_error("Cannot open inverse tape");
        uint64_t gate_count = 0, checkpoints = 0, next_base = initial.size(), line_number = 3;
        while (getline_source(line)) {
            ++line_number;
            if (line.rfind("// checkpoint ", 0) == 0) {
                unsigned long long index, base, size;
                used = 0;
                if (std::sscanf(line.c_str(), "// checkpoint %llu %llu %llu%n", &index, &base, &size, &used) != 3 || used != int(line.size()) || index != checkpoints || base != next_base || base > expected.size() || size > expected.size() - base)
                    throw std::runtime_error("Invalid checkpoint metadata");
                for (uint64_t k = base; k < base + size; ++k)
                    if (q[k] != expected[k]) throw std::runtime_error("Intermediate mismatch at checkpoint " + std::to_string(index) + ", wire " + std::to_string(k));
                for (uint64_t k = expected.size(); k < q.size(); ++k)
                    if (q[k]) throw std::runtime_error("Dirty scratch at checkpoint " + std::to_string(index));
                if (!std::equal(initial.begin(), initial.end(), q.begin())) throw std::runtime_error("Input overwritten");
                next_base += size;
                ++checkpoints;
                continue;
            }
            if (line.empty() || line.rfind("//", 0) == 0) continue;
            unsigned long long a=0, b=0, t=0;
            uint32_t arity=0;
            const char* cursor = line.c_str();
            if (line.rfind("ccx ", 0) == 0) { arity=3; cursor+=4; }
            else if (line.rfind("cx ", 0) == 0) { arity=2; cursor+=3; }
            else if (line.rfind("x ", 0) == 0) { arity=1; cursor+=2; }
            else throw std::runtime_error("Unsupported/invalid QASM at line " + std::to_string(line_number));
            if (arity >= 2) { a=wire(cursor); comma(cursor); }
            if (arity == 3) { b=wire(cursor); comma(cursor); }
            t=wire(cursor);
            if (*cursor++ != ';' || *cursor != '\0') throw std::runtime_error("Trailing/invalid QASM content");
            if (t >= count || (arity >= 2 && (a >= count || a == t)) || (arity == 3 && (b >= count || b == t || a == b)))
                throw std::runtime_error("Out-of-range or aliased gate operands");
            Gate g{uint32_t(a), uint32_t(b), uint32_t(t), arity};
            apply(q, g, mask);
            if (std::fwrite(&g, sizeof(g), 1, tape) != 1) throw std::runtime_error("Inverse tape write failed");
            ++gate_count;
        }
        int gzstatus = 0;
        gzerror(source, &gzstatus);
        gzclose(source);
        if (gzstatus != Z_OK && gzstatus != Z_STREAM_END) throw std::runtime_error("Compressed QASM read failed");
        if (next_base != expected.size()) throw std::runtime_error("Missing output checkpoints");
        if (!std::equal(expected.begin(), expected.end(), q.begin())) throw std::runtime_error("Final register mismatch");
        for (uint64_t i=expected.size(); i<q.size(); ++i)
            if (q[i]) throw std::runtime_error("Dirty scratch at circuit end");
        // Execute the inverse of the gates read from the serialized file.
        std::vector<Gate> block(65536);
        uint64_t remaining = gate_count;
        while (remaining) {
            uint64_t n = std::min<uint64_t>(remaining, block.size());
            remaining -= n;
            if (fseeko(tape, off_t(remaining * sizeof(Gate)), SEEK_SET) || std::fread(block.data(), sizeof(Gate), n, tape) != n)
                throw std::runtime_error("Inverse tape read failed");
            for (uint64_t i=n; i>0; --i) apply(q, block[i-1], mask);
        }
        std::fclose(tape);
        if (!std::equal(initial.begin(), initial.end(), q.begin())) throw std::runtime_error("Inverse changed input");
        for (uint64_t i=initial.size(); i<q.size(); ++i)
            if (q[i]) throw std::runtime_error("Inverse left dirty ancillas");
        std::cout << "{\"gate_count\":" << gate_count << ",\"checkpoints\":" << checkpoints << ",\"test_inputs\":" << lanes
                  << ",\"all_intermediates_match\":true,\"scratch_clean_at_every_checkpoint\":true,\"inverse_verified\":true}" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
