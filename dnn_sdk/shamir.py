import random

PRIME = 257  # Simple prime for byte-level splitting

def _eval_poly(x, coeffs):
    y = 0
    for c in reversed(coeffs):
        y = (y * x + c) % PRIME
    return y

def split_secret(secret_bytes, k, n):
    if k > n: raise ValueError("k must be <= n")
    shares = [[] for _ in range(n)]
    for byte in secret_bytes:
        coeffs = [byte] + [random.randint(1, PRIME - 1) for _ in range(k - 1)]
        for i in range(1, n + 1):
            shares[i - 1].append(_eval_poly(i, coeffs))
    return [bytes(s) for s in shares]

def combine_shares(shares):
    k = len(shares)
    length = len(shares[0])
    result = bytearray(length)
    for i in range(length):
        xs = [j + 1 for j in range(k)]
        ys = [share[i] for share in shares]
        val = 0
        for j in range(k):
            num = 1
            den = 1
            for m in range(k):
                if j != m:
                    num = (num * -xs[m]) % PRIME
                    den = (den * (xs[j] - xs[m])) % PRIME
            val = (val + ys[j] * num * pow(den, PRIME - 2, PRIME)) % PRIME
        result[i] = val
    return bytes(result)

if __name__ == "__main__":
    secret = b"my_super_secret_api_key_123"
    shares = split_secret(secret, 3, 5)
    print(f"Split into 5 shares. Need 3 to reconstruct.")
    for i, s in enumerate(shares):
        print(f"Share {i+1}: {s.hex()}")
    
    recovered = combine_shares(shares[:3])
    print(f"Recovered: {recovered.decode()}")
