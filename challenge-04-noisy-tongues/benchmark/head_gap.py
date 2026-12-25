"""Head-gap planning math for NT8 (score = 0.4*language F1 + 0.6*category F1).

Usage: python benchmark/head_gap.py > benchmark/head_gap.txt
"""
PUBLIC = {'S5': 0.58999, 'S7c': 0.59054}
TARGETS = {'NT8 minimum (0.75000)': 0.75000, 'beat first place (0.77700)': 0.77700 + 1e-5}
# S7 grouped OOF heads: in-sample (tau chosen on the same OOF) and nested category estimate
OOF = {'S7c OOF in-sample': (0.7781, 0.6550), 'S7c OOF nested category': (0.7781, 0.6375)}
print('Weights: total = 0.4*L + 0.6*C. One head fixed, the other must reach:')
for name, (L, C) in OOF.items():
    tot = 0.4 * L + 0.6 * C
    print(f'\n{name}: L {L:.4f} C {C:.4f} total {tot:.4f}')
    for tn, t in TARGETS.items():
        c_need = (t - 0.4 * L) / 0.6
        l_need = (t - 0.6 * C) / 0.4
        print(f'  {tn}: category alone {c_need:.4f} ({c_need - C:+.4f}); language alone {l_need:.4f} ({l_need - L:+.4f})'
              + ('  [language alone impossible, >1]' if l_need > 1 else ''))
print('\nPublic scale (head split unknown; gap divided by head weight):')
for tn, t in TARGETS.items():
    g = t - PUBLIC['S7c']
    print(f'  {tn}: gap {g:+.5f} from S7c 0.59054; category alone +{g / 0.6:.4f} F1, language alone +{g / 0.4:.4f} F1, '
          f'both heads equal +{g:.4f} F1 each')
print(f'\nOOF-to-public shortfall for S7c: {0.59054 - (0.4 * 0.7781 + 0.6 * 0.6550):+.4f} (in-sample OOF {0.4 * 0.7781 + 0.6 * 0.6550:.4f}); '
      f'S5: {0.58999 - 0.6092:+.4f} (OOF 0.6092)')
