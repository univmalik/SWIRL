// swirl256_keyed_fast.cpp
// ------------------------------------------------------------
// Optimized standalone implementation of the corrected/keyed
// SWIRL256 construction.
//
// Corrected design used here:
//   * 512-bit chaining state H
//   * 512-bit message block M
//   * 512-bit evolving round-key state K
//   * 512-bit data/cipher state S
//
// Compression:
//   K = H
//   S = M XOR K
//   for r = 0..7:
//       K = original Whirlpool key schedule round
//           - original Whirlpool S-box
//           - original Whirlpool ShiftColumns-style byte permutation
//           - original Whirlpool linear diffusion
//           - original Whirlpool RC[r]
//       S[0] ^= WMIX_RC[r]          // SWIRL constants touch DATA ONLY
//       S = mix64_each_lane(S)
//       S = byte_transpose(S)
//       S = Whirlpool linear diffusion(S)
//       S ^= K
//   H_next = H XOR M XOR S
//
// Optimization:
//   * Key path uses generated Whirlpool C-style tables that fuse:
//       S-box + ShiftColumns + linear diffusion.
//   * Data path uses generated raw linear tables that fuse:
//       byte transpose + linear diffusion.
//   * No GF(2^8) multiplication is performed inside the hot round loop.
//
// Build:
//   g++ -O3 -std=c++20 -march=native -funroll-loops swirl256_keyed_fast.cpp -o swirl256_keyed_fast
//
// Usage:
//   ./swirl256_keyed_fast -s "hello"
//   ./swirl256_keyed_fast -f file.bin
//   ./swirl256_keyed_fast --selftest

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace swirl256_keyed_fast {

using u8  = std::uint8_t;
using u64 = std::uint64_t;
using State = std::array<u64, 8>;

class SWIRL256 {
public:
    static constexpr std::size_t BLOCK_SIZE  = 64;
    static constexpr std::size_t DIGEST_SIZE = 32;
    static constexpr int ROUNDS = 8;

    SWIRL256() { reset(); }

    void reset() {
        H_.fill(0);
        buffer_.fill(0);
        bit_length_.fill(0);
        buffer_len_ = 0;
        finalized_ = false;
    }

    void update(const void* data, std::size_t len) {
        if (finalized_) throw std::runtime_error("Cannot update after final(). Call reset() first.");
        if (len == 0) return;

        const u8* p = static_cast<const u8*>(data);
        add_bits(static_cast<u64>(len) * 8ULL);

        if (buffer_len_ > 0) {
            const std::size_t take = std::min(len, BLOCK_SIZE - buffer_len_);
            std::memcpy(buffer_.data() + buffer_len_, p, take);
            buffer_len_ += take;
            p += take;
            len -= take;

            if (buffer_len_ == BLOCK_SIZE) {
                process_block(buffer_.data());
                buffer_len_ = 0;
            }
        }

        while (len >= BLOCK_SIZE) {
            process_block(p);
            p += BLOCK_SIZE;
            len -= BLOCK_SIZE;
        }

        if (len > 0) {
            std::memcpy(buffer_.data(), p, len);
            buffer_len_ = len;
        }
    }

    void update(const std::string& s) { update(s.data(), s.size()); }

    std::array<u8, DIGEST_SIZE> final() {
        if (finalized_) throw std::runtime_error("final() has already been called. Call reset() first.");
        finalized_ = true;

        // Whirlpool-style padding:
        // message || 1 bit || zero bits || 256-bit big-endian bit length
        buffer_[buffer_len_++] = 0x80;

        if (buffer_len_ > 32) {
            while (buffer_len_ < BLOCK_SIZE) buffer_[buffer_len_++] = 0x00;
            process_block(buffer_.data());
            buffer_len_ = 0;
        }

        while (buffer_len_ < 32) buffer_[buffer_len_++] = 0x00;
        std::memcpy(buffer_.data() + 32, bit_length_.data(), 32);
        process_block(buffer_.data());
        buffer_len_ = 0;

        // Final-only XOR folding from the full 512-bit chaining state:
        // D0 = H0 ^ H4, D1 = H1 ^ H5, D2 = H2 ^ H6, D3 = H3 ^ H7.
        std::array<u8, DIGEST_SIZE> out{};
        store_be64(out.data() +  0, H_[0] ^ H_[4]);
        store_be64(out.data() +  8, H_[1] ^ H_[5]);
        store_be64(out.data() + 16, H_[2] ^ H_[6]);
        store_be64(out.data() + 24, H_[3] ^ H_[7]);
        return out;
    }

    std::string final_hex() {
        const auto d = final();
        return hex(d.data(), d.size());
    }

    static std::string hex(const u8* data, std::size_t len) {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (std::size_t i = 0; i < len; ++i) {
            oss << std::setw(2) << static_cast<unsigned>(data[i]);
        }
        return oss.str();
    }

private:
    State H_{};
    std::array<u8, BLOCK_SIZE> buffer_{};
    std::array<u8, 32> bit_length_{}; // 256-bit big-endian bit counter
    std::size_t buffer_len_ = 0;
    bool finalized_ = false;

    static constexpr std::array<u8, 256> SBOX = {
        0x18,0x23,0xc6,0xe8,0x87,0xb8,0x01,0x4f,
        0x36,0xa6,0xd2,0xf5,0x79,0x6f,0x91,0x52,
        0x60,0xbc,0x9b,0x8e,0xa3,0x0c,0x7b,0x35,
        0x1d,0xe0,0xd7,0xc2,0x2e,0x4b,0xfe,0x57,
        0x15,0x77,0x37,0xe5,0x9f,0xf0,0x4a,0xda,
        0x58,0xc9,0x29,0x0a,0xb1,0xa0,0x6b,0x85,
        0xbd,0x5d,0x10,0xf4,0xcb,0x3e,0x05,0x67,
        0xe4,0x27,0x41,0x8b,0xa7,0x7d,0x95,0xd8,
        0xfb,0xee,0x7c,0x66,0xdd,0x17,0x47,0x9e,
        0xca,0x2d,0xbf,0x07,0xad,0x5a,0x83,0x33,
        0x63,0x02,0xaa,0x71,0xc8,0x19,0x49,0xd9,
        0xf2,0xe3,0x5b,0x88,0x9a,0x26,0x32,0xb0,
        0xe9,0x0f,0xd5,0x80,0xbe,0xcd,0x34,0x48,
        0xff,0x7a,0x90,0x5f,0x20,0x68,0x1a,0xae,
        0xb4,0x54,0x93,0x22,0x64,0xf1,0x73,0x12,
        0x40,0x08,0xc3,0xec,0xdb,0xa1,0x8d,0x3d,
        0x97,0x00,0xcf,0x2b,0x76,0x82,0xd6,0x1b,
        0xb5,0xaf,0x6a,0x50,0x45,0xf3,0x30,0xef,
        0x3f,0x55,0xa2,0xea,0x65,0xba,0x2f,0xc0,
        0xde,0x1c,0xfd,0x4d,0x92,0x75,0x06,0x8a,
        0xb2,0xe6,0x0e,0x1f,0x62,0xd4,0xa8,0x96,
        0xf9,0xc5,0x25,0x59,0x84,0x72,0x39,0x4c,
        0x5e,0x78,0x38,0x8c,0xd1,0xa5,0xe2,0x61,
        0xb3,0x21,0x9c,0x1e,0x43,0xc7,0xfc,0x04,
        0x51,0x99,0x6d,0x0d,0xfa,0xdf,0x7e,0x24,
        0x3b,0xab,0xce,0x11,0x8f,0x4e,0xb7,0xeb,
        0x3c,0x81,0x94,0xf7,0xb9,0x13,0x2c,0xd3,
        0xe7,0x6e,0xc4,0x03,0x56,0x44,0x7f,0xa9,
        0x2a,0xbb,0xc1,0x53,0xdc,0x0b,0x9d,0x6c,
        0x31,0x74,0xf6,0x46,0xac,0x89,0x14,0xe1,
        0x16,0x3a,0x69,0x09,0x70,0xb6,0xd0,0xed,
        0xcc,0x42,0x98,0xa4,0x28,0x5c,0xf8,0x86
    };

    // Original Whirlpool RCs: used only by the key schedule.
    static constexpr std::array<u64, 10> WHIRLPOOL_RC = {
        0x2EA27C99C49ECADCULL,  // fourth root of 5, bits 256-319
        0x60CDDFFDEAC79519ULL,  // fourth root of 5, bits 320-383

        0x5FCF9C0DAB2C0AF2ULL,  // cbrt(3), bits 256-319
        0x873C818C05C18213ULL,  // cbrt(3), bits 320-383

        0x95F9060875714587ULL,  // sqrt(2), bits 256-319
        0x5163FCDFB907B672ULL,  // sqrt(2), bits 320-383

        0x324E7738926CFBE5ULL,  // e, bits 256-319
        0xF4BF8D8D8C31D763ULL,  // e, bits 320-383

        0x452821E638D01377ULL,  // pi, bits 256-319
        0xBE5466CF34E90C6CULL,  // pi, bits 320-383
    };

    // SWIRL RCs: used only by the data path.
    static constexpr uint64_t WMIX_RC[10] = {
        0x243F6A8885A308D3ULL,  // pi, bits 0-63
        0x13198A2E03707344ULL,  // pi, bits 64-127

        0xB7E151628AED2A6AULL,  // e, bits 0-63
        0xBF7158809CF4F3C7ULL,  // e, bits 64-127

        0x6A09E667F3BCC908ULL,  // sqrt(2), bits 0-63
        0xB2FB1366EA957D3EULL,  // sqrt(2), bits 64-127

        0x7137449123EF65CDULL,  // cbrt(3), bits 0-63
        0xDE7F16C56E3267C0ULL,  // cbrt(3), bits 64-127

        0x7ECF2D7F7566E2DDULL,  // fourth root of 5, bits 0-63
        0x89CF3B30B3FA79CAULL,  // fourth root of 5, bits 64-127
    };

    static constexpr std::array<unsigned, 8> MDS = {1, 1, 4, 1, 8, 5, 2, 9};

    static inline u64 load_be64(const u8* p) {
        return (static_cast<u64>(p[0]) << 56) |
               (static_cast<u64>(p[1]) << 48) |
               (static_cast<u64>(p[2]) << 40) |
               (static_cast<u64>(p[3]) << 32) |
               (static_cast<u64>(p[4]) << 24) |
               (static_cast<u64>(p[5]) << 16) |
               (static_cast<u64>(p[6]) <<  8) |
                static_cast<u64>(p[7]);
    }

    static inline void store_be64(u8* p, u64 x) {
        p[0] = static_cast<u8>(x >> 56);
        p[1] = static_cast<u8>(x >> 48);
        p[2] = static_cast<u8>(x >> 40);
        p[3] = static_cast<u8>(x >> 32);
        p[4] = static_cast<u8>(x >> 24);
        p[5] = static_cast<u8>(x >> 16);
        p[6] = static_cast<u8>(x >>  8);
        p[7] = static_cast<u8>(x);
    }

    static inline u8 byte_be(u64 x, int byte_index) {
        return static_cast<u8>((x >> (56 - 8 * byte_index)) & 0xffULL);
    }

    static inline u64 pack8(u8 b0, u8 b1, u8 b2, u8 b3, u8 b4, u8 b5, u8 b6, u8 b7) {
        return (static_cast<u64>(b0) << 56) |
               (static_cast<u64>(b1) << 48) |
               (static_cast<u64>(b2) << 40) |
               (static_cast<u64>(b3) << 32) |
               (static_cast<u64>(b4) << 24) |
               (static_cast<u64>(b5) << 16) |
               (static_cast<u64>(b6) <<  8) |
                static_cast<u64>(b7);
    }

    static inline u8 gf_mul2(u8 x) {
        return static_cast<u8>((x << 1) ^ ((x & 0x80U) ? 0x1dU : 0x00U));
    }

    static inline u8 gf_mul(u8 x, unsigned n) {
        switch (n) {
            case 1: return x;
            case 2: return gf_mul2(x);
            case 4: return gf_mul2(gf_mul2(x));
            case 5: return static_cast<u8>(gf_mul(x, 4) ^ x);
            case 8: return gf_mul2(gf_mul(x, 4));
            case 9: return static_cast<u8>(gf_mul(x, 8) ^ x);
            default: throw std::runtime_error("Unsupported Whirlpool MDS coefficient");
        }
    }

    static inline u64 mix64(u64 z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z =  z ^ (z >> 31);
        return z;
    }

    struct Tables {
        // RAW[k][b] gives the 64-bit contribution of byte b at byte-column k
        // to one lane after Whirlpool's row-wise linear diffusion.
        std::array<std::array<u64, 256>, 8> RAW{};

        // KEY[k][b] is the same as RAW[k][SBOX[b]], used for the original
        // Whirlpool key schedule: S-box + ShiftColumns + linear diffusion.
        std::array<std::array<u64, 256>, 8> KEY{};

        Tables() {
            for (int k = 0; k < 8; ++k) {
                for (int b = 0; b < 256; ++b) {
                    const auto x = static_cast<u8>(b);
                    RAW[k][b] = pack8(
                        gf_mul(x, MDS[(0 - k) & 7]),
                        gf_mul(x, MDS[(1 - k) & 7]),
                        gf_mul(x, MDS[(2 - k) & 7]),
                        gf_mul(x, MDS[(3 - k) & 7]),
                        gf_mul(x, MDS[(4 - k) & 7]),
                        gf_mul(x, MDS[(5 - k) & 7]),
                        gf_mul(x, MDS[(6 - k) & 7]),
                        gf_mul(x, MDS[(7 - k) & 7])
                    );
                }
            }

            for (int k = 0; k < 8; ++k) {
                for (int b = 0; b < 256; ++b) {
                    KEY[k][b] = RAW[k][SBOX[static_cast<std::size_t>(b)]];
                }
            }
        }
    };

    static const Tables& tables() {
        static const Tables instance;
        return instance;
    }

    // Original Whirlpool key schedule round, table-fused.
    // Reference equivalent:
    //   K = SubBytes(K)
    //   K = ShiftColumns(K), where shifted[lane][col] = sub[(lane-col)&7][col]
    //   K = LinearDiffusion(K)
    //   K[0] ^= WHIRLPOOL_RC[r]
    static inline State key_round(const State& k, int r) {
        const auto& C = tables().KEY;
        State out{};

        for (int lane = 0; lane < 8; ++lane) {
            u64 v = 0;
            for (int col = 0; col < 8; ++col) {
                const int src_lane = (lane - col) & 7;
                v ^= C[col][byte_be(k[src_lane], col)];
            }
            out[lane] = v;
        }

        out[0] ^= WHIRLPOOL_RC[r];
        return out;
    }

    // SWIRL data round, table-fused.
    // Reference equivalent:
    //   S[0] ^= WMIX_RC[r]
    //   mixed[i] = mix64(S[i])
    //   transposed[dst_lane=j].byte[dst_byte=i] = mixed[src_lane=i].byte[j]
    //   S = LinearDiffusion(transposed)
    static inline State data_round(const State& s, int r) {
        const auto& T = tables().RAW;

        const u64 m0 = mix64(s[0] ^ WMIX_RC[r]);
        const u64 m1 = mix64(s[1]);
        const u64 m2 = mix64(s[2]);
        const u64 m3 = mix64(s[3]);
        const u64 m4 = mix64(s[4]);
        const u64 m5 = mix64(s[5]);
        const u64 m6 = mix64(s[6]);
        const u64 m7 = mix64(s[7]);

        State out{};

        // After byte transpose:
        //   transposed[dst_lane=j].byte[i] = mixed[src_lane=i].byte[j]
        // Then row-wise Whirlpool linear diffusion is applied to each dst_lane.
        // RAW[i][b] is the contribution of byte b placed at byte-position i.
        // Therefore output lane j uses byte j from every mixed lane.
        out[0] = T[0][byte_be(m0, 0)] ^ T[1][byte_be(m1, 0)] ^
                 T[2][byte_be(m2, 0)] ^ T[3][byte_be(m3, 0)] ^
                 T[4][byte_be(m4, 0)] ^ T[5][byte_be(m5, 0)] ^
                 T[6][byte_be(m6, 0)] ^ T[7][byte_be(m7, 0)];

        out[1] = T[0][byte_be(m0, 1)] ^ T[1][byte_be(m1, 1)] ^
                 T[2][byte_be(m2, 1)] ^ T[3][byte_be(m3, 1)] ^
                 T[4][byte_be(m4, 1)] ^ T[5][byte_be(m5, 1)] ^
                 T[6][byte_be(m6, 1)] ^ T[7][byte_be(m7, 1)];

        out[2] = T[0][byte_be(m0, 2)] ^ T[1][byte_be(m1, 2)] ^
                 T[2][byte_be(m2, 2)] ^ T[3][byte_be(m3, 2)] ^
                 T[4][byte_be(m4, 2)] ^ T[5][byte_be(m5, 2)] ^
                 T[6][byte_be(m6, 2)] ^ T[7][byte_be(m7, 2)];

        out[3] = T[0][byte_be(m0, 3)] ^ T[1][byte_be(m1, 3)] ^
                 T[2][byte_be(m2, 3)] ^ T[3][byte_be(m3, 3)] ^
                 T[4][byte_be(m4, 3)] ^ T[5][byte_be(m5, 3)] ^
                 T[6][byte_be(m6, 3)] ^ T[7][byte_be(m7, 3)];

        out[4] = T[0][byte_be(m0, 4)] ^ T[1][byte_be(m1, 4)] ^
                 T[2][byte_be(m2, 4)] ^ T[3][byte_be(m3, 4)] ^
                 T[4][byte_be(m4, 4)] ^ T[5][byte_be(m5, 4)] ^
                 T[6][byte_be(m6, 4)] ^ T[7][byte_be(m7, 4)];

        out[5] = T[0][byte_be(m0, 5)] ^ T[1][byte_be(m1, 5)] ^
                 T[2][byte_be(m2, 5)] ^ T[3][byte_be(m3, 5)] ^
                 T[4][byte_be(m4, 5)] ^ T[5][byte_be(m5, 5)] ^
                 T[6][byte_be(m6, 5)] ^ T[7][byte_be(m7, 5)];

        out[6] = T[0][byte_be(m0, 6)] ^ T[1][byte_be(m1, 6)] ^
                 T[2][byte_be(m2, 6)] ^ T[3][byte_be(m3, 6)] ^
                 T[4][byte_be(m4, 6)] ^ T[5][byte_be(m5, 6)] ^
                 T[6][byte_be(m6, 6)] ^ T[7][byte_be(m7, 6)];

        out[7] = T[0][byte_be(m0, 7)] ^ T[1][byte_be(m1, 7)] ^
                 T[2][byte_be(m2, 7)] ^ T[3][byte_be(m3, 7)] ^
                 T[4][byte_be(m4, 7)] ^ T[5][byte_be(m5, 7)] ^
                 T[6][byte_be(m6, 7)] ^ T[7][byte_be(m7, 7)];

        return out;
    }

    void add_bits(u64 bits) {
        for (int i = 31; i >= 0 && bits != 0; --i) {
            const u64 sum = static_cast<u64>(bit_length_[i]) + (bits & 0xffULL);
            bit_length_[i] = static_cast<u8>(sum & 0xffULL);
            bits = (bits >> 8) + (sum >> 8);
        }
    }

    void process_block(const u8* block_bytes) {
        State M{};
        for (int i = 0; i < 8; ++i) M[i] = load_be64(block_bytes + i * 8);

        State K = H_;
        State S{};
        for (int i = 0; i < 8; ++i) S[i] = M[i] ^ K[i];

        for (int r = 0; r < ROUNDS; ++r) {
            K = key_round(K, r);
            S = data_round(S, r);
            for (int i = 0; i < 8; ++i) S[i] ^= K[i];
        }

        for (int i = 0; i < 8; ++i) H_[i] ^= M[i] ^ S[i];
    }
};

std::string hash_string(const std::string& s) {
    SWIRL256 h;
    h.update(s);
    return h.final_hex();
}

std::string hash_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open file: " + path);

    SWIRL256 h;
    std::array<char, 1 << 20> buf{};

    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0) h.update(buf.data(), static_cast<std::size_t>(got));
    }

    if (in.bad()) throw std::runtime_error("Error while reading file: " + path);
    return h.final_hex();
}

} // namespace swirl256_keyed_fast

static void usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " -s \"text to hash\"\n"
        << "  " << argv0 << " -f file.bin\n"
        << "  " << argv0 << " --selftest\n\n"
        << "Output: SWIRL256 digest as 64 lowercase hex characters.\n";
}

static int selftest() {
    struct Vec { const char* msg; const char* expected; };

    const Vec tests[] = {
        {"", "e16cdbaab3bce02b134a12b1012371a278b18de365e44df76f9b93375e1e5926"},
        {"a", "5982bfa0e00204e428e7cd3845159924ea6287188c1e938e48b9790862f331c6"},
        {"abc", "3a6a68b5af948d1f5984a511b6b23e6d7891ed6e7ca826e8630c0bbe666ab71e"},
        {"hello", "b7d3d5fbac17965d844e5976e78a3cbe3d40c1aa61b1c418c5ae17e52e54b683"},
        {"The mouse that the cat hit that the dog bit that the fly landed on ran away", "56271cc343ac4eea8cc1c329e3fceafcbf61b9fffedaa74c6c8aa393896e18be"}
    };

    bool ok = true;
    for (const auto& t : tests) {
        const std::string got = swirl256_keyed_fast::hash_string(t.msg);
        const bool pass = got == t.expected;
        std::cout << "SWIRL256(\"" << t.msg << "\") = " << got << "\n"
                  << (pass ? "PASS" : "FAIL") << "\n\n";
        ok = ok && pass;
    }

    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--selftest") return selftest();

        if (argc < 3) {
            usage(argv[0]);
            return 1;
        }

        const std::string mode = argv[1];

        if (mode == "-s" || mode == "--string") {
            std::cout << swirl256_keyed_fast::hash_string(argv[2]) << "\n";
            return 0;
        }

        if (mode == "-f" || mode == "--file") {
            std::cout << swirl256_keyed_fast::hash_file(argv[2]) << "  " << argv[2] << "\n";
            return 0;
        }

        usage(argv[0]);
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
