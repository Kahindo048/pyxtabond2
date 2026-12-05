version 17
set more off
clear all
capture log close
* cluster() needs Mata's speed-favoring mode (session only)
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

which xtabond2

use "../data/panel.dta", clear
xtset country_id Year
di as txt _n "=== p_d1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq
if _rc di as err "case p_d1 failed: " _rc
else pyx_save p_d1
di as txt _n "=== p_d1r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq robust
if _rc di as err "case p_d1r failed: " _rc
else pyx_save p_d1r
di as txt _n "=== p_d1s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq small
if _rc di as err "case p_d1s failed: " _rc
else pyx_save p_d1s
di as txt _n "=== p_d2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep
if _rc di as err "case p_d2 failed: " _rc
else pyx_save p_d2
di as txt _n "=== p_d2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust
if _rc di as err "case p_d2r failed: " _rc
else pyx_save p_d2r
di as txt _n "=== p_d2rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust small
if _rc di as err "case p_d2rs failed: " _rc
else pyx_save p_d2rs
di as txt _n "=== p_d2s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep small
if _rc di as err "case p_d2s failed: " _rc
else pyx_save p_d2s
di as txt _n "=== p_dcol24 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 4) collapse) iv(Ide) noleveleq
if _rc di as err "case p_dcol24 failed: " _rc
else pyx_save p_dcol24
di as txt _n "=== p_dfod2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust orthogonal
if _rc di as err "case p_dfod2r failed: " _rc
else pyx_save p_dfod2r
di as txt _n "=== p_dh1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq h(1)
if _rc di as err "case p_dh1 failed: " _rc
else pyx_save p_dh1
di as txt _n "=== p_dh2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq robust h(2)
if _rc di as err "case p_dh2r failed: " _rc
else pyx_save p_dh2r
di as txt _n "=== p_s1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide)
if _rc di as err "case p_s1 failed: " _rc
else pyx_save p_s1
di as txt _n "=== p_s1rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust small
if _rc di as err "case p_s1rs failed: " _rc
else pyx_save p_s1rs
di as txt _n "=== p_s2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep
if _rc di as err "case p_s2 failed: " _rc
else pyx_save p_s2
di as txt _n "=== p_s2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust
if _rc di as err "case p_s2r failed: " _rc
else pyx_save p_s2r
di as txt _n "=== p_s2s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep small
if _rc di as err "case p_s2s failed: " _rc
else pyx_save p_s2s
di as txt _n "=== p_s2rsc ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .) collapse) iv(Ide) twostep robust small
if _rc di as err "case p_s2rsc failed: " _rc
else pyx_save p_s2rsc
di as txt _n "=== p_sfod1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) orthogonal
if _rc di as err "case p_sfod1 failed: " _rc
else pyx_save p_sfod1
di as txt _n "=== p_sfod2rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small orthogonal
if _rc di as err "case p_sfod2rs failed: " _rc
else pyx_save p_sfod2rs
di as txt _n "=== p_sh1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) h(1)
if _rc di as err "case p_sh1 failed: " _rc
else pyx_save p_sh1
di as txt _n "=== p_sh2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust h(2)
if _rc di as err "case p_sh2r failed: " _rc
else pyx_save p_sh2r
di as txt _n "=== p_sar4 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust artests(4)
if _rc di as err "case p_sar4 failed: " _rc
else pyx_save p_sar4
di as txt _n "=== p_sarlev ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust arlevels
if _rc di as err "case p_sarlev failed: " _rc
else pyx_save p_sarlev
di as txt _n "=== p_sclid ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small cluster(country_id)
if _rc di as err "case p_sclid failed: " _rc
else pyx_save p_sclid
di as txt _n "=== p_sclreg1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust small cluster(region_id)
if _rc di as err "case p_sclreg1 failed: " _rc
else pyx_save p_sclreg1
di as txt _n "=== p_sclreg2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .) collapse) iv(Ide) twostep robust cluster(region_id)
if _rc di as err "case p_sclreg2 failed: " _rc
else pyx_save p_sclreg2
di as txt _n "=== p_sgroups ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 2) eq(diff)) iv(Ide, eq(level)) iv(Labor) twostep robust
if _rc di as err "case p_sgroups failed: " _rc
else pyx_save p_sgroups

use "../data/panel_unb.dta", clear
xtset country_id Year
di as txt _n "=== u_d1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq
if _rc di as err "case u_d1 failed: " _rc
else pyx_save u_d1
di as txt _n "=== u_d1r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq robust
if _rc di as err "case u_d1r failed: " _rc
else pyx_save u_d1r
di as txt _n "=== u_d1s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq small
if _rc di as err "case u_d1s failed: " _rc
else pyx_save u_d1s
di as txt _n "=== u_d2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep
if _rc di as err "case u_d2 failed: " _rc
else pyx_save u_d2
di as txt _n "=== u_d2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust
if _rc di as err "case u_d2r failed: " _rc
else pyx_save u_d2r
di as txt _n "=== u_d2rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust small
if _rc di as err "case u_d2rs failed: " _rc
else pyx_save u_d2rs
di as txt _n "=== u_d2s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep small
if _rc di as err "case u_d2s failed: " _rc
else pyx_save u_d2s
di as txt _n "=== u_dcol24 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 4) collapse) iv(Ide) noleveleq
if _rc di as err "case u_dcol24 failed: " _rc
else pyx_save u_dcol24
di as txt _n "=== u_dfod2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq twostep robust orthogonal
if _rc di as err "case u_dfod2r failed: " _rc
else pyx_save u_dfod2r
di as txt _n "=== u_dh1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq h(1)
if _rc di as err "case u_dh1 failed: " _rc
else pyx_save u_dh1
di as txt _n "=== u_dh2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) noleveleq robust h(2)
if _rc di as err "case u_dh2r failed: " _rc
else pyx_save u_dh2r
di as txt _n "=== u_s1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide)
if _rc di as err "case u_s1 failed: " _rc
else pyx_save u_s1
di as txt _n "=== u_s1rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust small
if _rc di as err "case u_s1rs failed: " _rc
else pyx_save u_s1rs
di as txt _n "=== u_s2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep
if _rc di as err "case u_s2 failed: " _rc
else pyx_save u_s2
di as txt _n "=== u_s2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust
if _rc di as err "case u_s2r failed: " _rc
else pyx_save u_s2r
di as txt _n "=== u_s2s ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep small
if _rc di as err "case u_s2s failed: " _rc
else pyx_save u_s2s
di as txt _n "=== u_s2rsc ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .) collapse) iv(Ide) twostep robust small
if _rc di as err "case u_s2rsc failed: " _rc
else pyx_save u_s2rsc
di as txt _n "=== u_sfod1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) orthogonal
if _rc di as err "case u_sfod1 failed: " _rc
else pyx_save u_sfod1
di as txt _n "=== u_sfod2rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small orthogonal
if _rc di as err "case u_sfod2rs failed: " _rc
else pyx_save u_sfod2rs
di as txt _n "=== u_sh1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) h(1)
if _rc di as err "case u_sh1 failed: " _rc
else pyx_save u_sh1
di as txt _n "=== u_sh2r ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust h(2)
if _rc di as err "case u_sh2r failed: " _rc
else pyx_save u_sh2r
di as txt _n "=== u_sar4 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust artests(4)
if _rc di as err "case u_sar4 failed: " _rc
else pyx_save u_sar4
di as txt _n "=== u_sarlev ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust arlevels
if _rc di as err "case u_sarlev failed: " _rc
else pyx_save u_sarlev
di as txt _n "=== u_sclid ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small cluster(country_id)
if _rc di as err "case u_sclid failed: " _rc
else pyx_save u_sclid
di as txt _n "=== u_sclreg1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust small cluster(region_id)
if _rc di as err "case u_sclreg1 failed: " _rc
else pyx_save u_sclreg1
di as txt _n "=== u_sclreg2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .) collapse) iv(Ide) twostep robust cluster(region_id)
if _rc di as err "case u_sclreg2 failed: " _rc
else pyx_save u_sclreg2
di as txt _n "=== u_sgroups ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth, lag(2 3) collapse) gmm(Capital, lag(1 2) eq(diff)) iv(Ide, eq(level)) iv(Labor) twostep robust
if _rc di as err "case u_sgroups failed: " _rc
else pyx_save u_sgroups

use "../data/abdata.dta", clear
xtset id year
di as txt _n "=== ab_d1r ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 .)) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq robust
if _rc di as err "case ab_d1r failed: " _rc
else pyx_save ab_d1r
di as txt _n "=== ab_d2r ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 .)) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case ab_d2r failed: " _rc
else pyx_save ab_d2r
di as txt _n "=== ab_s1 ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 .)) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984)
if _rc di as err "case ab_s1 failed: " _rc
else pyx_save ab_s1
di as txt _n "=== ab_s2rs ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 .)) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984) twostep robust small
if _rc di as err "case ab_s2rs failed: " _rc
else pyx_save ab_s2rs
di as txt _n "=== ab_s2rcfod ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 .) collapse) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984) twostep robust orthogonal
if _rc di as err "case ab_s2rcfod failed: " _rc
else pyx_save ab_s2rcfod
di as txt _n "=== ab_dl3 ==="
capture noisily xtabond2 n L1.n L2.n w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984, gmm(n, lag(2 3)) iv(w L1.w k L1.k L2.k ys L1.ys L2.ys yr1980 yr1981 yr1982 yr1983 yr1984) noleveleq twostep robust
if _rc di as err "case ab_dl3 failed: " _rc
else pyx_save ab_dl3

use "../data/panel.dta", clear
xtset country_id Year
di as txt _n "=== v1a_h1 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) h(1)
if _rc di as err "case v1a_h1 failed: " _rc
else pyx_save v1a_h1
di as txt _n "=== v1b_h2 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) h(2)
if _rc di as err "case v1b_h2 failed: " _rc
else pyx_save v1b_h2
di as txt _n "=== v1c_h3 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide)
if _rc di as err "case v1c_h3 failed: " _rc
else pyx_save v1c_h3
di as txt _n "=== v2_ar4 ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) artests(4)
if _rc di as err "case v2_ar4 failed: " _rc
else pyx_save v2_ar4
di as txt _n "=== v3_arlev ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) arlevels
if _rc di as err "case v3_arlev failed: " _rc
else pyx_save v3_arlev
di as txt _n "=== v5_clreg ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small cluster(region_id)
if _rc di as err "case v5_clreg failed: " _rc
else pyx_save v5_clreg
di as txt _n "=== v6_s1rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) robust small
if _rc di as err "case v6_s1rs failed: " _rc
else pyx_save v6_s1rs

use "../data/panel_gap.dta", clear
xtset country_id Year
di as txt _n "=== v7_gap ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide)
if _rc di as err "case v7_gap failed: " _rc
else pyx_save v7_gap

use "../data/panel_late.dta", clear
xtset country_id Year
di as txt _n "=== v8_late ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide)
if _rc di as err "case v8_late failed: " _rc
else pyx_save v8_late

use "../data/panel.dta", clear
xtset country_id Year
di as txt _n "=== v9a_s2rs ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth Capital, lag(2 .)) iv(Ide) twostep robust small
if _rc di as err "case v9a_s2rs failed: " _rc
else pyx_save v9a_s2rs
di as txt _n "=== v4_groups ==="
capture noisily xtabond2 Growth L1.Growth Capital Labor Wage Investment Ide, gmm(Growth, lag(2 4) collapse) gmm(Capital, lag(2 .)) iv(Ide)
if _rc di as err "case v4_groups failed: " _rc
else pyx_save v4_groups

use "../data/sim2000.dta", clear
xtset id t
di as txt _n "=== sim_d2r ==="
capture noisily xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) noleveleq twostep robust
if _rc di as err "case sim_d2r failed: " _rc
else pyx_save sim_d2r
di as txt _n "=== sim_s2rc ==="
capture noisily xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
if _rc di as err "case sim_s2rc failed: " _rc
else pyx_save sim_s2rc

use "../data/abdata.dta", clear
xtset id year
di as txt _n "=== ops_ab ==="
capture noisily xtabond2 n L.n L(0/1).w D.k LD.k, gmm(L.n, lag(1 3)) iv(L(0/1).w D.k LD.k) noleveleq twostep robust
if _rc di as err "case ops_ab failed: " _rc
else pyx_save ops_ab

use "../data/panel_gap.dta", clear
xtset country_id Year
di as txt _n "=== ops_gap ==="
capture noisily xtabond2 Growth L(1/2).Growth Capital D.Labor, gmm(L.Growth, lag(1 3) collapse) gmm(Capital, lag(2 .)) iv(D.Labor) twostep robust
if _rc di as err "case ops_gap failed: " _rc
else pyx_save ops_gap
exit, clear
