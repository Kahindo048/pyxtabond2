version 17
set more off
clear all
mata: mata set matafavor speed
which xtabond2
di "processors: " c(processors) " / machine: " c(processors_mach)
* warm-up (loads the Mata library)
use "../data/bench_200_10.dta", clear
xtset id t
quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
use "../data/bench_10000_10.dta", clear
xtset id t
file open pyxfh using "../out/bench_paired_F.csv", write append text
timer clear 1
timer on 1
capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
timer off 1
if _rc file write pyxfh "N10000_T10_c_2r,stata,." _n
else {
    quietly timer list 1
    file write pyxfh "N10000_T10_c_2r,stata," %12.6f (r(t1)) _n
}
file close pyxfh
exit, clear
