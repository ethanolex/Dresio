## Calibration and measurements
1. Manually measure middle finger with ruler and input reference value 
2. Press 'c' to start 6s calibration with MediaPipe to measure the bone segment lengths and lock the values (First 3 values printed, with ‘verified’ tag, display the calibrated and locked lengths of the fingers, which will remain constant throughout the session)
3. Pose varying lengths (i.e. GRID GAP (4-8) and var1-7) are measured continuously, as they will change depending on pose
4. Angles measured, but accepted only when the adjacent bone segments satisfy the deviation and observability checks (i.e. the live measurement of the bone segment lengths are close to their calibrated locked values AND they can be sufficiently observed)

Calibration must be done per session/person 
