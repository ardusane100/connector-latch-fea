"""Fills the numbers of the results into report/report.tex.in and runs LaTeX. No result is typed by hand in the tables."""
import subprocess, re
import numpy as np
from geometry import Design, hook_length, key_points, LENGTH, mesh
from simulate import summary
from figures import table, levels, richardson, START, best_design, path
from style import plt, colourbar

opt = best_design(); V = {}
s0, s1 = summary(table('start3d_3')), summary(table('optimum3d_3')); pct = lambda a, b: 100*(b/a-1)
sg = lambda v, f='%.0f': ('$-$' if v < 0 else '$+$')+(f % abs(v))+'\\,\\%'
V['DSTRAIN'], V['DFIN'] = '%.0f' % -pct(s0[2], s1[2]), '%.0f' % -pct(s0[0], s1[0])
V['S0'], V['S1'], V['E0'], V['FIN0'] = '%.0f' % s0[3], '%.0f' % s1[3], '%.2f' % (100*s0[2]), '%.1f' % s0[0]
V['YIELDTEXT'] = 'from above to below the yield stress of a typical unfilled PBT (53\\,MPa)' if s0[3] > 53 > s1[3] else 'CHECK'
V['DEFL'] = '0.9'; V['S0L'], V['S1L'] = '%.0f' % (s0[3]*2200/2600), '%.0f' % (s1[3]*2200/2600); assert s0[3]*2200/2600 > 53 > s1[3]
X, C = mesh(opt, 3, 3); V['NEL'], V['NNODE'] = '%d' % len(C), '%d' % len(X)

# verification table: "Q8: text   value" and "HEX20: text   value"
rows = {}
for l in open('results/verification.txt'):
    m = re.match(r'(Q8|HEX20)(?:, nu = ([\d.]+))?: (.*?)\s{2,}(\S+)$', l.rstrip()); k, nu, t, v = m.groups(); rows.setdefault((re.sub(r' at \d+ points', '', t), nu or ''), {})[k] = v
num = lambda v: '--' if v is None else ('$%s\\times10^{%d}$' % (v.split('e')[0], int(v.split('e')[1])) if 'e' in v else v)
label = {'mesh volume / exact volume': 'Mesh volume divided by exact volume', 'patch test, force at inner nodes / largest force': 'Patch test on the graded mesh: relative force at inner nodes', 'patch test, scatter of the uniform stress': 'Patch test: relative scatter of the uniform stress',
         'rigid rotation by 40 deg, largest nodal force (N)': 'Rigid rotation by $40^\\circ$: largest nodal force (N)', 'tangent against finite differences, with sliding contact': 'Tangent with sliding contact against finite differences: relative error'}
tab = [(label[t]+' & %s & %s\\\\') % (num(d.get('Q8')), num(d.get('HEX20'))) for (t, nu), d in rows.items() if t in label]
b = {(k, nu): d[k] for (t, nu), d in rows.items() if 'bending' in t for k in d}
tab += ['Bending of the uniform beam divided by beam theory, $\\nu=0$ & -- & %s\\\\' % b['HEX20', '0.00'], 'Bending of the uniform beam divided by beam theory, $\\nu=0.38$ & %s & %s\\\\' % (b['Q8', '0.38'], b['HEX20', '0.38'])]
V['PLATE'] = '%.0f' % (100*(1/float(b['HEX20', '0.38'])-1)); en = lambda t: 100*abs(t[-1, 10]-t[-1, 7]-t[-1, 8]-t[-1, 9])/t[-1, 10]
tab += ['Energy balance over the full cycle: error relative to the external work & %.2f\\,\\%% & %.2f\\,\\%%\\\\' % (en(table('conv2d_3')), en(table('start3d_3')))]; V['VTAB'] = '\n'.join(tab)

# mesh convergence
ct, G = [], {}
for kind, n, lay in (('conv2d_%d', '2D', 0), ('start3d_%d', '3D', 1)):
    L = levels(kind); S = np.array([summary(table(kind % l)) for l in L]); h = 1/np.array(L, float)
    for l, s in zip(L, S): ct.append('%s & %d & %d & %.2f & %.2f & %.2f & %.1f\\\\' % (n if l == 1 else '', l, len(mesh(START, l, l*lay)[1]), s[0], s[1], 100*s[2], s[3]))
    G[n] = [richardson(h, S[:, j]) for j in (2, 3)]; G[n+'S'] = S; g = G[n]
    ct.append('\\multicolumn{5}{@{}l}{\\quad extrapolated to zero element size} & %.2f & %.1f\\\\' % (100*g[0][1], g[1][1])); ct.append('\\multicolumn{5}{@{}l}{\\quad GCI of the finest mesh} & %.1f\\,\\%% & %.1f\\,\\%%\\\\' % (g[0][2], g[1][2])+('\\midrule' if n == '2D' else ''))
    print(n, 'order, limit, GCI', g)
V['CTAB'] = '\n'.join(ct); S2, S3 = G['2DS'], G['3DS']; e = 100*abs(S2[2, 2]/G['2D'][0][1]-1)
V['CONVTEXT'] = ('In 2D the strain and the stress converge with an observed order of %.1f and %.1f, close to the theoretical order of 2. The GCI of the finest mesh is %.1f\\,\\%% for the strain and %.1f\\,\\%% for the stress. '
    'The forces change by less than %.1f\\,\\%% from level 2 on. Level 3 was chosen for all further runs. Its strain is %.1f\\,\\%% below the extrapolated value. The 3D model at level 3 gives %.1f\\,\\%% higher forces than the 2D model and a strain within %.1f\\,\\%%.') % (
    G['2D'][0][0], G['2D'][1][0], G['2D'][0][2], G['2D'][1][2], max(.1, np.ceil(1000*np.max(np.ptp(S2[1:, :2], 0)/S2[1:, :2].min(0)))/10), e, 100*np.mean(S3[2, :2]/S2[2, :2]-1), np.ceil(1000*abs(S3[2, 2]/S2[2, 2]-1))/10)

# hand calculation (Bayer guide): lever arm to the hook edge
l = key_points(START)['h1'][0]; ee = 1.5*START.h0*.9/l**2; P = 4*START.h0**2/6*2600*ee/l; t = np.tan(np.radians(30)); V['LEVER'], V['EHAND'], V['WHAND'] = '%.2f' % l, '%.2f' % (100*ee), '%.1f' % (P*(.25+t)/(1-.25*t))

T = table('designs'); V['NLHS'] = '%d' % np.sum(T[:, 0] == 1)
for l in open('results/surrogate.txt'):
    m = re.match(r'(insertion|pull-out|strain)\s+leave-one-out error ([\d.]+)', l)
    if m: V['LOO_'+{'i': 'I', 'p': 'O', 's': 'E'}[m.group(1)[0]]] = '%.1f' % float(m.group(2))

r0 = [('Root thickness $h_0$ (mm)', START.h0, opt.h0, '%.2f'), ('Thickness at the hook $\\tau h_0$ (mm)', START.h0*START.taper, opt.h0*opt.taper, '%.2f'), ('Fillet radius $r$ (mm)', START.r, opt.r, '%.2f'), ('Lead-in angle $\\alpha$ ($^\\circ$)', START.a_in, opt.a_in, '%.0f'),
      ('Return angle $\\beta$ ($^\\circ$)', START.a_out, opt.a_out, '%.0f'), ('Hook length (mm)', hook_length(START), hook_length(opt), '%.2f')]
area = lambda d: sum(np.abs(np.trapz(y, x)) for x, y in [np.array([key_points(d)[k] for k in ('t1', 'b1', 'b2', 'b3', 'h2', 'h1', 'b0', 't2')]).T])
mt = ['%s & %s & %s & \\\\' % (n, f % a, f % b) for n, a, b, f in r0]; mt[-1] += '\\midrule'
mt += ['%s & %s & %s & %s\\\\' % (n, f % (k*a), f % (k*b), sg(pct(a, b))) for n, a, b, f, k in (('Peak insertion force (N)', s0[0], s1[0], '%.1f', 1), ('Peak pull-out force (N)', s0[1], s1[1], '%.1f', 1), ('Largest principal strain in the beam (\\%)', s0[2], s1[2], '%.2f', 100), ('Largest von Mises stress in the beam (MPa)', s0[3], s1[3], '%.1f', 1))]
V['MTAB'] = '\n'.join(mt)
exec(open('report/text.py').read())                               # the paragraphs that quote results: OPTTEXT, SENSTEXT, RECS, CONCLUSION

f = plt.figure(figsize=(1.0, 2.6)); colourbar(f, [.30, .03, .18, .82], fontsize=7.5); f.savefig('figs/bar.pdf'); plt.close(f)
s = open('report/report.tex.in').read()
for k, v in V.items(): s = s.replace('@%s@' % k, v)
assert not re.findall(r'@[A-Z_0-9]+@', s), re.findall(r'@[A-Z_0-9]+@', s)
open('report/report.tex', 'w').write(s)
r = subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', '-quiet', 'report.tex'], cwd='report', stdout=subprocess.PIPE, stderr=subprocess.STDOUT); print(r.stdout.decode()[-600:] if r.returncode else 'report built')

# the README quotes the same numbers
import shutil
if not r.returncode: shutil.copy('report/report.pdf', 'report/Dusane_Connector_Latch_FEA_Optimisation.pdf')
p = lambda a, b: '%s%.0f %%' % ('−' if b < a else '+', abs(pct(a, b)))
V['ROWS'] = '\n'.join('| %s | %s | %s | %s |' % (n, f % (k*a), f % (k*b), p(a, b)) for n, a, b, f, k in (('Largest von Mises stress in the beam (MPa)', s0[3], s1[3], '%.1f', 1), ('Largest principal strain in the beam (%)', s0[2], s1[2], '%.2f', 100),
    ('Peak insertion force (N)', s0[0], s1[0], '%.1f', 1), ('Peak pull-out force (N)', s0[1], s1[1], '%.1f', 1)))
V['EN2'], V['EN3'], V['ORDER'], V['GCI'] = '%.2f' % en(table('conv2d_3')), '%.2f' % en(table('start3d_3')), '%.1f' % G['2D'][0][0], '%.1f' % G['2D'][0][2]
s = open('report/README.md.in').read()
for k, v in V.items(): s = s.replace('@%s@' % k, v)
assert not re.findall(r'@[A-Z_0-9]+@', s); open('README.md', 'w').write(s)
