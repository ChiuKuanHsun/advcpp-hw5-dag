# minify2.py SRC DST: minify.py, then drop whitespace that C++ does not need (outside literals and preprocessor lines)
import io, subprocess, sys
src, dst = sys.argv[1], sys.argv[2]
tmp = dst + '.m1'
subprocess.run([sys.executable, __file__.replace('minify2.py', 'minify.py'), src, tmp], check=True, stdout=subprocess.DEVNULL)
s = io.open(tmp, encoding='utf-8', newline='').read()
W = lambda c: c.isalnum() or c == '_'
OPS = set('+-*/%&|^<>=!:.#?~')
out = []
i, n = 0, len(s)
line_start = True
in_pp = False
while i < n:
    c = s[i]
    if line_start:
        j = i
        while j < n and s[j] in ' \t': j += 1
        in_pp = j < n and s[j] == '#'
        line_start = False
    if in_pp:
        # copy the directive (with continuations) verbatim
        while i < n:
            if s[i] == '\n' and not (i > 0 and s[i - 1] == '\\'): break
            out.append(s[i]); i += 1
        if i < n: out.append('\n'); i += 1
        line_start = True
        continue
    if c == '"' or c == "'":
        # raw string?
        if c == '"' and i > 0 and s[i - 1] == 'R' and (i < 2 or not W(s[i - 2]) or s[i - 2] in 'uL8'):
            k = s.index('(', i); delim = s[i + 1:k]; e = s.index(')' + delim + '"', k) + len(delim) + 2
            out.append(s[i:e]); i = e; continue
        j = i + 1
        while j < n and s[j] != c:
            j += 2 if s[j] == '\\' else 1
        out.append(s[i:j + 1]); i = j + 1; continue
    if c in ' \t\n':
        j = i
        nl = False
        while j < n and s[j] in ' \t\n':
            nl |= s[j] == '\n'; j += 1
        # next line a preprocessor directive -> keep the newline
        if nl and j < n and s[j] == '#':
            out.append('\n'); i = j; line_start = True; continue
        a = out[-1][-1] if out and out[-1] else ''
        b = s[j] if j < n else ''
        if a and b and ((W(a) and W(b)) or (a in OPS and b in OPS) or (a in '"\'' and W(b)) or (W(a) and b in '"\'')):
            out.append(' ')
        i = j
        continue
    out.append(c); i += 1
r = ''.join(out)
io.open(dst, 'w', encoding='utf-8', newline='\n').write(r)
print(len(r.encode('utf-8')), 'bytes')
