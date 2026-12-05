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
file open pyxfh using "../out/bench_stata.csv", write replace text
file write pyxfh "key,rep,seconds" _n

use "../data/bench_200_10.dta", clear
xtset id t
di as txt "N200_T10_nc_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N200_T10_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T10_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T10_nc_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N200_T10_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T10_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T10_c_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N200_T10_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T10_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T10_c_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N200_T10_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T10_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_200_20.dta", clear
xtset id t
di as txt "N200_T20_nc_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N200_T20_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T20_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T20_nc_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N200_T20_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T20_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T20_c_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N200_T20_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T20_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N200_T20_c_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N200_T20_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N200_T20_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_1000_10.dta", clear
xtset id t
di as txt "N1000_T10_nc_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N1000_T10_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T10_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T10_nc_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N1000_T10_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T10_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T10_c_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N1000_T10_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T10_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T10_c_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N1000_T10_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T10_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_1000_20.dta", clear
xtset id t
di as txt "N1000_T20_nc_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N1000_T20_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T20_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T20_nc_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N1000_T20_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T20_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T20_c_1"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N1000_T20_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T20_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N1000_T20_c_2r"
forvalues r = 1/5 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N1000_T20_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N1000_T20_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_5000_10.dta", clear
xtset id t
di as txt "N5000_T10_nc_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N5000_T10_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T10_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T10_nc_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N5000_T10_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T10_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T10_c_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N5000_T10_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T10_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T10_c_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N5000_T10_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T10_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_5000_20.dta", clear
xtset id t
di as txt "N5000_T20_nc_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N5000_T20_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T20_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T20_nc_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N5000_T20_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T20_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T20_c_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N5000_T20_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T20_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N5000_T20_c_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N5000_T20_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N5000_T20_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_10000_10.dta", clear
xtset id t
di as txt "N10000_T10_nc_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N10000_T10_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T10_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T10_nc_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N10000_T10_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T10_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T10_c_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N10000_T10_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T10_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T10_c_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N10000_T10_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T10_c_2r,`r'," %12.6f (r(t1)) _n
    }
}

use "../data/bench_10000_20.dta", clear
xtset id t
di as txt "N10000_T20_nc_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w)
    timer off 1
    if _rc file write pyxfh "N10000_T20_nc_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T20_nc_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T20_nc_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .)) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N10000_T20_nc_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T20_nc_2r,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T20_c_1"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w)
    timer off 1
    if _rc file write pyxfh "N10000_T20_c_1,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T20_c_1,`r'," %12.6f (r(t1)) _n
    }
}
di as txt "N10000_T20_c_2r"
forvalues r = 1/3 {
    timer clear 1
    timer on 1
    capture quietly xtabond2 y L1.y x w, gmm(y x, lag(2 .) collapse) iv(w) twostep robust
    timer off 1
    if _rc file write pyxfh "N10000_T20_c_2r,`r',." _n
    else {
        quietly timer list 1
        file write pyxfh "N10000_T20_c_2r,`r'," %12.6f (r(t1)) _n
    }
}
file close pyxfh
exit, clear
