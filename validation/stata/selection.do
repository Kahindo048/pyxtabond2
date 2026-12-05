version 17
set more off
clear all
capture log close
mata: mata set matafavor speed

mata:
void pyx_export(string scalar fname, real matrix M)
{
    real scalar fh, i, j
    string scalar line
    if (fileexists(fname)) unlink(fname)
    fh = fopen(fname, "w")
    for (i = 1; i <= rows(M); i++) {
        line = strofreal(M[i,1], "%21.15g")
        for (j = 2; j <= cols(M); j++) line = line + "," + strofreal(M[i,j], "%21.15g")
        fput(fh, line)
    }
    fclose(fh)
}
real scalar pyx_get(string scalar name)
{
    real matrix v
    v = st_numscalar(name)
    return(rows(v) ? v : .)
}
real colvector pyx_scal()
{
    real scalar F
    F = pyx_get("e(F)") < .
    return(pyx_get("e(N)") \ pyx_get("e(N_g)") \ pyx_get("e(j)") \
        pyx_get("e(sargan)") \ pyx_get("e(sar_df)") \ pyx_get("e(sarganp)") \
        pyx_get("e(hansen)") \ pyx_get("e(hansenp)") \
        (F ? pyx_get("e(F)") : pyx_get("e(chi2)")) \ pyx_get("e(df_m)") \
        (F ? pyx_get("e(F_p)") : pyx_get("e(chi2p)")))
}
real matrix pyx_ar()
{
    real scalar i, K
    real matrix A
    K = pyx_get("e(artests)")
    A = J(K, 2, .)
    for (i = 1; i <= K; i++) {
        A[i, 1] = pyx_get("e(ar" + strofreal(i) + ")")
        A[i, 2] = pyx_get("e(ar" + strofreal(i) + "p)")
    }
    return(A)
}
end

program define pyx_save
    args tag
    mata: pyx_export("../out/`tag'_b.csv", st_matrix("e(b)")')
    mata: pyx_export("../out/`tag'_V.csv", st_matrix("e(V)"))
    mata: pyx_export("../out/`tag'_scal.csv", pyx_scal())
    mata: pyx_export("../out/`tag'_ar.csv", pyx_ar())
    tempname d
    capture matrix `d' = e(diffsargan)
    if !_rc mata: pyx_export("../out/`tag'_diffsargan.csv", st_matrix("e(diffsargan)"))
end

mata:
real colvector pyx_sel_scal(real scalar sargan)
{
    real scalar J, Jp, j, k, n
    J = sargan ? pyx_get("e(sargan)") : pyx_get("e(hansen)")
    Jp = sargan ? pyx_get("e(sarganp)") : pyx_get("e(hansenp)")
    j = pyx_get("e(j)")
    k = cols(st_matrix("e(b)"))
    n = pyx_get("e(N_g)")
    return(pyx_get("e(N)") \ n \ j \ k \ J \ Jp \
        J - (j - k) * ln(n) \ J - 2.1 * (j - k) * ln(ln(n)) \ J - 2 * (j - k))
}
end

program define pyx_save_sel
    args tag sargan
    mata: pyx_export("../out/`tag'_b.csv", st_matrix("e(b)")')
    mata: pyx_export("../out/`tag'_se.csv", sqrt(diagonal(st_matrix("e(V)"))))
    mata: pyx_export("../out/`tag'_scal.csv", pyx_sel_scal(`sargan'))
    mata: pyx_export("../out/`tag'_ar.csv", pyx_ar()[|1, 1 \ 2, 2|])
end

which xtabond2

use "../data/bench_200_10.dta", clear
xtset id t
capture drop pyx_*
gen byte pyx_obs = !missing(y, L.y, L2.y, L3.y, x, L.x, L2.x, w)
gen byte pyx_common = pyx_obs & L.pyx_obs == 1
di as txt _n "=== sel_sim_s2rc_c0 ==="
capture noisily xtabond2 y L.y x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c0 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c0 0
di as txt _n "=== sel_sim_s2rc_c1 ==="
capture noisily xtabond2 y L.y x L.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c1 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c1 0
di as txt _n "=== sel_sim_s2rc_c2 ==="
capture noisily xtabond2 y L.y x L.x L2.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c2 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c2 0
di as txt _n "=== sel_sim_s2rc_c3 ==="
capture noisily xtabond2 y L.y L2.y x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c3 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c3 0
di as txt _n "=== sel_sim_s2rc_c4 ==="
capture noisily xtabond2 y L.y L2.y x L.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c4 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c4 0
di as txt _n "=== sel_sim_s2rc_c5 ==="
capture noisily xtabond2 y L.y L2.y x L.x L2.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c5 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c5 0
di as txt _n "=== sel_sim_s2rc_c6 ==="
capture noisily xtabond2 y L.y L2.y L3.y x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c6 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c6 0
di as txt _n "=== sel_sim_s2rc_c7 ==="
capture noisily xtabond2 y L.y L2.y L3.y x L.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c7 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c7 0
di as txt _n "=== sel_sim_s2rc_c8 ==="
capture noisily xtabond2 y L.y L2.y L3.y x L.x L2.x w if pyx_common, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sel_sim_s2rc_c8 failed: " _rc
else pyx_save_sel sel_sim_s2rc_c8 0

use "../data/abdata.dta", clear
xtset id year
capture drop pyx_*
gen byte pyx_obs = !missing(n, L.n, L2.n, w, L.w, k, L.k, L2.k, yr1980, yr1981, yr1982, yr1983, yr1984)
gen byte pyx_common = pyx_obs & L.pyx_obs == 1
di as txt _n "=== sel_ab_d2r_c0 ==="
capture noisily xtabond2 n L.n w k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c0 failed: " _rc
else pyx_save_sel sel_ab_d2r_c0 0
di as txt _n "=== sel_ab_d2r_c1 ==="
capture noisily xtabond2 n L.n w k L.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c1 failed: " _rc
else pyx_save_sel sel_ab_d2r_c1 0
di as txt _n "=== sel_ab_d2r_c2 ==="
capture noisily xtabond2 n L.n w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c2 failed: " _rc
else pyx_save_sel sel_ab_d2r_c2 0
di as txt _n "=== sel_ab_d2r_c3 ==="
capture noisily xtabond2 n L.n w L.w k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c3 failed: " _rc
else pyx_save_sel sel_ab_d2r_c3 0
di as txt _n "=== sel_ab_d2r_c4 ==="
capture noisily xtabond2 n L.n w L.w k L.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c4 failed: " _rc
else pyx_save_sel sel_ab_d2r_c4 0
di as txt _n "=== sel_ab_d2r_c5 ==="
capture noisily xtabond2 n L.n w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c5 failed: " _rc
else pyx_save_sel sel_ab_d2r_c5 0
di as txt _n "=== sel_ab_d2r_c6 ==="
capture noisily xtabond2 n L.n L2.n w k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c6 failed: " _rc
else pyx_save_sel sel_ab_d2r_c6 0
di as txt _n "=== sel_ab_d2r_c7 ==="
capture noisily xtabond2 n L.n L2.n w k L.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c7 failed: " _rc
else pyx_save_sel sel_ab_d2r_c7 0
di as txt _n "=== sel_ab_d2r_c8 ==="
capture noisily xtabond2 n L.n L2.n w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c8 failed: " _rc
else pyx_save_sel sel_ab_d2r_c8 0
di as txt _n "=== sel_ab_d2r_c9 ==="
capture noisily xtabond2 n L.n L2.n w L.w k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c9 failed: " _rc
else pyx_save_sel sel_ab_d2r_c9 0
di as txt _n "=== sel_ab_d2r_c10 ==="
capture noisily xtabond2 n L.n L2.n w L.w k L.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c10 failed: " _rc
else pyx_save_sel sel_ab_d2r_c10 0
di as txt _n "=== sel_ab_d2r_c11 ==="
capture noisily xtabond2 n L.n L2.n w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 .)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_d2r_c11 failed: " _rc
else pyx_save_sel sel_ab_d2r_c11 0

use "../data/panel_unb.dta", clear
xtset country_id Year
capture drop pyx_*
gen byte pyx_obs = !missing(Growth, L.Growth, L2.Growth, Capital, L.Capital, Labor)
bysort country_id (Year): gen long pyx_cum = sum(pyx_obs)
by country_id: gen long pyx_tot = pyx_cum[_N]
gen byte pyx_common = pyx_obs & pyx_tot > pyx_cum
xtset country_id Year
di as txt _n "=== sel_unb_sfod1_c0 ==="
capture noisily xtabond2 Growth L.Growth Capital Labor if pyx_common, gmm(Growth Capital, lag(2 4)) iv(Labor) orthogonal
if _rc di as err "case sel_unb_sfod1_c0 failed: " _rc
else pyx_save_sel sel_unb_sfod1_c0 1
di as txt _n "=== sel_unb_sfod1_c1 ==="
capture noisily xtabond2 Growth L.Growth Capital L.Capital Labor if pyx_common, gmm(Growth Capital, lag(2 4)) iv(Labor) orthogonal
if _rc di as err "case sel_unb_sfod1_c1 failed: " _rc
else pyx_save_sel sel_unb_sfod1_c1 1
di as txt _n "=== sel_unb_sfod1_c2 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth Capital Labor if pyx_common, gmm(Growth Capital, lag(2 4)) iv(Labor) orthogonal
if _rc di as err "case sel_unb_sfod1_c2 failed: " _rc
else pyx_save_sel sel_unb_sfod1_c2 1
di as txt _n "=== sel_unb_sfod1_c3 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth Capital L.Capital Labor if pyx_common, gmm(Growth Capital, lag(2 4)) iv(Labor) orthogonal
if _rc di as err "case sel_unb_sfod1_c3 failed: " _rc
else pyx_save_sel sel_unb_sfod1_c3 1

use "../data/panel_gap.dta", clear
xtset country_id Year
capture drop pyx_*
gen byte pyx_obs = !missing(Growth, L.Growth, L2.Growth, L3.Growth, Capital, L.Capital, Labor, Ide)
gen byte pyx_common = pyx_obs & L.pyx_obs == 1
di as txt _n "=== sel_gap_s1rs_c0 ==="
capture noisily xtabond2 Growth L.Growth Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c0 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c0 0
di as txt _n "=== sel_gap_s1rs_c1 ==="
capture noisily xtabond2 Growth L.Growth Capital L.Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c1 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c1 0
di as txt _n "=== sel_gap_s1rs_c2 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c2 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c2 0
di as txt _n "=== sel_gap_s1rs_c3 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth Capital L.Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c3 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c3 0
di as txt _n "=== sel_gap_s1rs_c4 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth L3.Growth Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c4 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c4 0
di as txt _n "=== sel_gap_s1rs_c5 ==="
capture noisily xtabond2 Growth L.Growth L2.Growth L3.Growth Capital L.Capital Labor Ide if pyx_common, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 3) collapse) iv(Labor Ide) robust small
if _rc di as err "case sel_gap_s1rs_c5 failed: " _rc
else pyx_save_sel sel_gap_s1rs_c5 0

use "../data/abdata.dta", clear
xtset id year
capture drop pyx_*
gen byte pyx_obs = !missing(n, L.n, L2.n, k, L.k, L2.k, w, yr1980, yr1981, yr1982, yr1983, yr1984)
bysort id (year): gen long pyx_cum = sum(pyx_obs)
by id: gen long pyx_tot = pyx_cum[_N]
gen byte pyx_common = pyx_obs & pyx_tot > pyx_cum
xtset id year
di as txt _n "=== sel_ab_dfod2r_c0 ==="
capture noisily xtabond2 n L.n k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c0 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c0 0
di as txt _n "=== sel_ab_dfod2r_c1 ==="
capture noisily xtabond2 n L.n k L.k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c1 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c1 0
di as txt _n "=== sel_ab_dfod2r_c2 ==="
capture noisily xtabond2 n L.n k L.k L2.k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c2 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c2 0
di as txt _n "=== sel_ab_dfod2r_c3 ==="
capture noisily xtabond2 n L.n L2.n k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c3 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c3 0
di as txt _n "=== sel_ab_dfod2r_c4 ==="
capture noisily xtabond2 n L.n L2.n k L.k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c4 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c4 0
di as txt _n "=== sel_ab_dfod2r_c5 ==="
capture noisily xtabond2 n L.n L2.n k L.k L2.k w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n, lag(2 4)) iv(w L.w k L.k L2.k yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust orthogonal
if _rc di as err "case sel_ab_dfod2r_c5 failed: " _rc
else pyx_save_sel sel_ab_dfod2r_c5 0

use "../data/abdata.dta", clear
xtset id year
capture drop pyx_*
gen byte pyx_obs = !missing(n, L.n, L2.n, w, L.w, yr1980, yr1981, yr1982, yr1983, yr1984)
gen byte pyx_common = pyx_obs & L.pyx_obs == 1
di as txt _n "=== sel_ab_dil2r_c0 ==="
capture noisily xtabond2 n L.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 2)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c0 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c0 0
di as txt _n "=== sel_ab_dil2r_c1 ==="
capture noisily xtabond2 n L.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 2)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c1 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c1 0
di as txt _n "=== sel_ab_dil2r_c2 ==="
capture noisily xtabond2 n L.n L2.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 2)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c2 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c2 0
di as txt _n "=== sel_ab_dil2r_c3 ==="
capture noisily xtabond2 n L.n L2.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 2)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c3 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c3 0
di as txt _n "=== sel_ab_dil2r_c4 ==="
capture noisily xtabond2 n L.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 3)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c4 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c4 0
di as txt _n "=== sel_ab_dil2r_c5 ==="
capture noisily xtabond2 n L.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 3)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c5 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c5 0
di as txt _n "=== sel_ab_dil2r_c6 ==="
capture noisily xtabond2 n L.n L2.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 3)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c6 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c6 0
di as txt _n "=== sel_ab_dil2r_c7 ==="
capture noisily xtabond2 n L.n L2.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 3)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c7 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c7 0
di as txt _n "=== sel_ab_dil2r_c8 ==="
capture noisily xtabond2 n L.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 .)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c8 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c8 0
di as txt _n "=== sel_ab_dil2r_c9 ==="
capture noisily xtabond2 n L.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 .)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c9 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c9 0
di as txt _n "=== sel_ab_dil2r_c10 ==="
capture noisily xtabond2 n L.n L2.n w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 .)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c10 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c10 0
di as txt _n "=== sel_ab_dil2r_c11 ==="
capture noisily xtabond2 n L.n L2.n w L.w yr1980 yr1981 yr1982 yr1983 yr1984 if pyx_common, gmm(n w, lag(2 .)) iv(yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case sel_ab_dil2r_c11 failed: " _rc
else pyx_save_sel sel_ab_dil2r_c11 0

use "../data/bench_200_10.dta", clear
xtset id t
capture drop pyx_*
gen byte pyx_obs = !missing(y, L.y, L2.y, x, L.x, w)
gen byte pyx_common = pyx_obs & L.pyx_obs == 1
di as txt _n "=== sel_sim_sil1rc_c0 ==="
capture noisily xtabond2 y L.y x w if pyx_common, gmm(y, lag(2 2) collapse) gmm(x, lag(1 1) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c0 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c0 0
di as txt _n "=== sel_sim_sil1rc_c1 ==="
capture noisily xtabond2 y L.y x L.x w if pyx_common, gmm(y, lag(2 2) collapse) gmm(x, lag(1 1) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c1 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c1 0
di as txt _n "=== sel_sim_sil1rc_c2 ==="
capture noisily xtabond2 y L.y L2.y x w if pyx_common, gmm(y, lag(2 2) collapse) gmm(x, lag(1 1) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c2 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c2 0
di as txt _n "=== sel_sim_sil1rc_c3 ==="
capture noisily xtabond2 y L.y L2.y x L.x w if pyx_common, gmm(y, lag(2 2) collapse) gmm(x, lag(1 1) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c3 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c3 0
di as txt _n "=== sel_sim_sil1rc_c4 ==="
capture noisily xtabond2 y L.y x w if pyx_common, gmm(y, lag(2 4) collapse) gmm(x, lag(1 3) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c4 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c4 0
di as txt _n "=== sel_sim_sil1rc_c5 ==="
capture noisily xtabond2 y L.y x L.x w if pyx_common, gmm(y, lag(2 4) collapse) gmm(x, lag(1 3) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c5 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c5 0
di as txt _n "=== sel_sim_sil1rc_c6 ==="
capture noisily xtabond2 y L.y L2.y x w if pyx_common, gmm(y, lag(2 4) collapse) gmm(x, lag(1 3) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c6 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c6 0
di as txt _n "=== sel_sim_sil1rc_c7 ==="
capture noisily xtabond2 y L.y L2.y x L.x w if pyx_common, gmm(y, lag(2 4) collapse) gmm(x, lag(1 3) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c7 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c7 0
di as txt _n "=== sel_sim_sil1rc_c8 ==="
capture noisily xtabond2 y L.y x w if pyx_common, gmm(y, lag(2 .) collapse) gmm(x, lag(1 .) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c8 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c8 0
di as txt _n "=== sel_sim_sil1rc_c9 ==="
capture noisily xtabond2 y L.y x L.x w if pyx_common, gmm(y, lag(2 .) collapse) gmm(x, lag(1 .) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c9 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c9 0
di as txt _n "=== sel_sim_sil1rc_c10 ==="
capture noisily xtabond2 y L.y L2.y x w if pyx_common, gmm(y, lag(2 .) collapse) gmm(x, lag(1 .) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c10 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c10 0
di as txt _n "=== sel_sim_sil1rc_c11 ==="
capture noisily xtabond2 y L.y L2.y x L.x w if pyx_common, gmm(y, lag(2 .) collapse) gmm(x, lag(1 .) collapse) iv(w) robust
if _rc di as err "case sel_sim_sil1rc_c11 failed: " _rc
else pyx_save_sel sel_sim_sil1rc_c11 0
exit, clear
