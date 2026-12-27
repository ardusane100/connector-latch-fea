# Paragraphs of the report that quote results. Run by src/build_report.py, which provides V, T, s0, s1, opt and the helpers.
n_search = int(np.sum(T[:, 0] > 1)); N, F, O = table('neighbours'), table('friction'), table('tradeoff'); R = table('recommended')[0]
ch = lambda k, c: (N[2*k+1, c]-N[2*k, c])/2/R[c-1]*100                       # change for +10 % of the range, c: 7 insertion, 8 pull-out, 9 strain
ok = np.isfinite(O[:, 9]); err = np.max(np.abs(O[ok, 11]/O[ok, 8]-1))*100; at = lambda f, c: float(O[np.isclose(O[:, 0], f), c][0])
fr = lambda k, m: F[(F[:, 0] == k) & np.isclose(F[:, 1], m)][0]
steps = lambda k: 'mm' if k in (0, 2) else ''

V['OPTTEXT'] = r'''Figure~\ref{fig:hist}a shows all %d analysed designs. The search found the best region in its first batch, and the later batches returned to the same design. I take this as convergence. Table~\ref{tab:main} compares the two designs, with the optimum rounded to 0.05\,mm and $1^\circ$.

The optimum uses three effects. The strong taper spreads the bending along the beam. The large fillet removes the strain concentration at the root. The steeper return face raises the pull-out force, so the beam does not need to be stiffer. The flatter lead-in face lowers the insertion force and uses the hook length that the steeper return face sets free.

The new shape needs some more room at the wall. The root is %.2f\,mm thicker, and the fillets reach %.1f\,mm above and below the beam.

Three variables end at the limit of their range: the taper, the fillet radius and the return angle. The optimum is therefore set by the limits that I chose for moulding and release, not by the algorithm. A return angle above $65^\circ$ was not allowed, because the latch approaches self-locking at $90^\circ-\arctan\mu=76^\circ$.

Figure~\ref{fig:hist}b gives the trade-off between strain and holding force. A pull-out force of %.1f\,N needs a strain of at least %.2f\,\%%, and %.1f\,N needs %.2f\,\%%. Finite element runs at the marked points agree with the Kriging prediction of the strain within %.1f\,\%%. Above 7\,N the limit on the insertion force becomes active, and the strain rises faster.''' % (
    len(T), opt.h0-START.h0, opt.r, 4.0, 100*at(4, 8), 8.0, 100*at(8, 8), np.ceil(10*err)/10)

V['SENSTEXT'] = r'''Figure~\ref{fig:sens}a shows how the optimised design reacts to small changes. The root thickness is the most important dimension. An increase of %.2f\,mm changes the strain by $%+.0f$\,\%%, the insertion force by $%+.0f$\,\%% and the pull-out force by $%+.0f$\,\%%. The return angle acts mainly on the pull-out force, and the lead-in angle only on the insertion force. These two angles can therefore be used to tune the forces at almost constant strain.

Friction changes both forces but hardly the strain. Between friction coefficients of 0.15 and 0.35 the insertion force of the optimised design goes from %.1f to %.1f\,N and the pull-out force from %.1f to %.1f\,N (Fig.~\ref{fig:sens}b). The optimised design has the lower insertion force and the higher pull-out force over the whole range, so the improvement does not depend on the friction value.''' % (
    .08, ch(0, 9), ch(0, 7), ch(0, 8), fr(1, .15)[2], fr(1, .35)[2], fr(1, .15)[3], fr(1, .35)[3])
assert all(fr(1, m)[2] < fr(0, m)[2] and fr(1, m)[3] > fr(0, m)[3] for m in (.15, .2, .3, .35))

V['RECS'] = '\n'.join(r'\item '+x for x in (
    r'\textbf{Shape.} Use a beam that tapers from %.2f\,mm at the root to %.2f\,mm at the hook, a root fillet of %.1f\,mm, a lead-in angle of $%.0f^\circ$ and a return angle of $%.0f^\circ$.' % (opt.h0, opt.h0*opt.taper, opt.r, opt.a_in, opt.a_out),
    r'\textbf{Tolerance.} Put the tightest tolerance on the root thickness. It has the largest effect on strain and forces.',
    r'\textbf{More holding force.} Read the required strain from Fig.~\ref{fig:hist}b and increase $h_0$. Do not make the return face steeper than $65^\circ$ without a release feature.',
    r'\textbf{Lower mating force.} Reduce the lead-in angle if the connector has room for a longer hook. The strain does not change.',
    r'\textbf{Repeated mating.} The design guide~\cite{bayer} allows about 60\,\%% of the single-use strain for frequent mating. The optimised design uses %.0f\,\%% of the yield strain of 3.5\,\%%~\cite{basf}, the starting design %.0f\,\%%. The allowable strain of the chosen grade has to come from its supplier.' % (100*s1[2]/.035, 100*s0[2]/.035)))

V['CONCLUSION'] = r'''A verified finite element model of the full mating cycle was combined with Kriging-based optimisation. At the same pull-out force, beam length, width and hook length, the optimised latch has %.0f\,\%% less strain and %.0f\,\%% less insertion force than the starting design. The gain comes from the taper, the larger root fillet and a better split of the hook length between lead-in and return face. The trade-off curve gives the lowest strain for other holding forces, so it can be used directly to size a latch of this type.''' % (-pct(s0[2], s1[2]), -pct(s0[0], s1[0]))
