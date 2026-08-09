import re
raw_lines = open('main.tex', encoding='utf-8').read().split('\n')
code_lines = []
for line in raw_lines:
    out = []
    i = 0
    while i < len(line):
        if line[i] == '%' and (i == 0 or line[i-1] != '\\'):
            break
        out.append(line[i]); i += 1
    code_lines.append(''.join(out))
text = '\n'.join(code_lines)
depth = 0
for ch in text:
    if ch == '{': depth += 1
    elif ch == '}': depth -= 1
print('Brace depth:', depth)
cite_keys = set()
for m in re.finditer(r'\\cite\{([^}]*)\}', text):
    for k in m.group(1).split(','):
        cite_keys.add(k.strip())
bibitem_keys = set(re.findall(r'\\bibitem\{([^}]*)\}', text))
print('Cited but no bibitem:', cite_keys - bibitem_keys or 'none')
print('Bibitem but never cited:', bibitem_keys - cite_keys or 'none')
labels = set(re.findall(r'\\label\{([^}]*)\}', text))
refs = set(re.findall(r'\\ref\{([^}]*)\}', text))
print('Referenced but no label:', refs - labels or 'none')
print('ok')
