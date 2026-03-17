from random import randint

p1 = []
p2 = []
result = []
for i in range(30):
    p1_current = randint(1, 3)
    p2_current = randint(1, 3)
    if p1_current == 1:
        p1_ch = 'R'
    if p1_current == 2:
        p1_ch = 'P'
    if p1_current == 3:
        p1_ch = 'S'
    if p2_current == 1:
        p2_ch = 'R'
    if p2_current == 2:
        p2_ch = 'P'
    if p2_current == 3:
        p2_ch = 'S'
    p1.append(p1_ch)
    p2.append(p2_ch)
    if p1_ch == p2_ch:
        result.append(0)
    elif p1_ch == 'R':
        if p2_ch == 'P':
            result.append(-1)
        elif p2_ch == 'S':
            result.append(1)
    elif p1_ch == 'P':
        if p2_ch == 'R':
            result.append(1)
        elif p2_ch == 'S':
            result.append(-1)
    elif p1_ch == 'S':
        if p2_ch == 'R':
            result.append(-1)
        elif p2_ch == 'P':
            result.append(1)

print(result)
print(p1)
print(p2)