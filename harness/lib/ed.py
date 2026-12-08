import sys
p, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read(); assert s.count(a) == 1, f"{s.count(a)} matches for {a!r}"; open(p, 'w').write(s.replace(a, b))
