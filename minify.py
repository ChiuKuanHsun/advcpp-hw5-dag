# minify.py SRC DST: strip comments, blank lines and indentation from a C++ source (string/char literals kept)
import io, sys
src, dst = sys.argv[1], sys.argv[2]
s = io.open(src, encoding='utf-8', newline='').read().replace('\r\n', '\n')
out = []
i, n = 0, len(s)
while i < n:
    c = s[i]
    if c == '"' or c == "'":
        q = c
        j = i + 1
        while j < n and s[j] != q:
            if s[j] == '\\':
                j += 2
            else:
                j += 1
        out.append(s[i:j + 1])
        i = j + 1
    elif s.startswith('R"', i) and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == '_')):
        k = s.index('(', i)
        delim = s[i + 2:k]
        e = s.index(')' + delim + '"', k)
        out.append(s[i:e + len(delim) + 2])
        i = e + len(delim) + 2
    elif s.startswith('//', i):
        j = s.find('\n', i)
        # keep line continuation semantics: a // comment cannot continue a macro line meaningfully here
        i = n if j < 0 else j
    elif s.startswith('/*', i):
        j = s.index('*/', i + 2)
        out.append(' ')
        i = j + 2
    else:
        out.append(c)
        i += 1
t = ''.join(out)
lines = []
for ln in t.split('\n'):
    st = ln.strip()
    if not st:
        continue
    lines.append(st)
# join continuation lines are kept as they are (each ends with backslash)
io.open(dst, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')
print(len('\n'.join(lines)), 'bytes')
