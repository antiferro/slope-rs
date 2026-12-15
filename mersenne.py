"""My Mersenne Twister"""

# I'd like to use the RNG with same algorithm
# that is, given the same seed, yield the same seqeunce of number,
# between my Rust and Julia LLM engines.
# Currently I use the default, Xoshiro++ RNG for Julia,
# but I don't know how Julia's implementation
# seed from 1 UInt64 (Xoshiro++ needs four UInt64s).
# Julia also provides Mersenne Twister RNG in base Julia.
# And it appears that there's a standard algorithm for seeding.
# So my idea is to use Mersenne Twister in Julia
# and I'll implement it in Rust also.

# Reference implementation (C, BSD):
# https://www.math.sci.hiroshima-u.ac.jp/m-mat/MT/MT2002/emt19937ar.html

from argparse import ArgumentParser

N = 624
M = 397
MATRIX_A = 0x9908b0df


class Rng:
    def __init__(self, seed: int) -> None:
        self.mt = [seed & 0xffff_ffff]
        for mti in range(1, N):
            mt = 1812433253 * (self.mt[mti - 1] ^ (self.mt[mti - 1] >> 30)) + mti;
            mt &= 0xffff_ffff
            self.mt.append(mt)

        self.mti = N

    def gen(self) -> int:
        if self.mti >= N:
            # > a default initial seed is used (from the reference implemntation)
            # Noted! "5489"

            for kk in range(0, N - M):
                y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff)
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ [0, MATRIX_A][y & 0x1]

            for kk in range(N - M, N - 1):
                y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff)
                self.mt[kk] = self.mt[kk + (M - N)] ^ (y >> 1) ^ [0, MATRIX_A][y & 0x1]

            y = (self.mt[N - 1] & 0x8000_0000) | (self.mt[0] & 0x7fff_ffff)
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ [0, MATRIX_A][y & 0x1]

            self.mti = 0

        y = self.mt[self.mti]
        self.mti += 1

        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        y ^= y >> 18

        return y


def main():
    parser = ArgumentParser()
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    rng = Rng(args.seed)
    print(rng.mt)
    print([hex(rng.gen()) for _ in range(10)])


main()
