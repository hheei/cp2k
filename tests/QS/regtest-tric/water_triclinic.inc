&FORCE_EVAL
  METHOD FIST
  STRESS_TENSOR ANALYTICAL
  &MM
    &FORCEFIELD
      &BEND
        ATOMS H O H
        K 0.12
        THETA0 [deg] 109.47
      &END BEND
      &BOND
        ATOMS O H
        K [angstrom^-2*hartree] 1.77
        R0 [angstrom] 1.0
      &END BOND
      &CHARGE
        ATOM O
        CHARGE -0.82
      &END CHARGE
      &CHARGE
        ATOM H
        CHARGE 0.41
      &END CHARGE
      &NONBONDED
        &LENNARD-JONES
          ATOMS O O
          EPSILON [K_e] 78.2
          RCUT [angstrom] 9.0
          SIGMA [angstrom] 3.166
        &END LENNARD-JONES
        &LENNARD-JONES
          ATOMS O H
          EPSILON 0.0
          RCUT [angstrom] 9.0
          SIGMA [angstrom] 3.0
        &END LENNARD-JONES
        &LENNARD-JONES
          ATOMS H H
          EPSILON 0.0
          RCUT [angstrom] 9.0
          SIGMA [angstrom] 3.0
        &END LENNARD-JONES
      &END NONBONDED
    &END FORCEFIELD
    &POISSON
      &EWALD
        ALPHA 0.40
        EWALD_TYPE SPME
        GMAX 24
        O_SPLINE 6
      &END EWALD
    &END POISSON
  &END MM
  &SUBSYS
    &CELL
      A 4.49 0.00 0.00
      B 2.75 4.14 0.00
      C 0.71 1.06 7.34
    &END CELL
    &COORD
      O   0.47  -1.27   0.34
      H   1.27  -0.76   0.67
      H  -0.35  -0.74   0.62
      O   2.70   0.23   1.30
      H   2.84   1.16   0.93
      H   2.96   0.27   2.28
      O   1.86   4.53   4.01
      H   2.66   3.98   4.29
      H   2.02   5.47   4.34
      O   4.12   3.04   4.97
      H   4.06   3.29   5.95
      H   4.92   3.53   4.61
    &END COORD
    &TOPOLOGY
      CONNECTIVITY GENERATE
      &GENERATE
        CREATE_MOLECULES T
      &END GENERATE
    &END TOPOLOGY
  &END SUBSYS
&END FORCE_EVAL
