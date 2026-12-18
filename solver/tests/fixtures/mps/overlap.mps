NAME DISKS
ROWS
 N LOSS
 L FIRST
 L SECOND
COLUMNS
 score[1] LOSS -1 FIRST 0
 score[2] LOSS -2 FIRST 0
 score[2] SECOND 0
 score[3] LOSS -1 SECOND 0
RHS
 rhs FIRST 2 SECOND 2
BOUNDS
 FR B score[1]
 FR B score[2]
 FR B score[3]
QCMATRIX FIRST
 score[1] score[1] 1
 score[2] score[2] 1
QCMATRIX SECOND
 score[2] score[2] 1
 score[3] score[3] 1
ENDATA
