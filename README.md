## Calibration and measurements
1. Manually measure middle finger with ruler and input reference value 
2. Press 'c' to start 6s calibration with MediaPipe to measure the bone segment lengths and lock the values (First 3 values printed, with ‘verified’ tag, display the calibrated and locked lengths of the fingers, which will remain constant throughout the session)
3. Pose varying lengths (i.e. GRID GAP (4-8) and var1-7) are measured continuously, as they will change depending on pose
4. Angles measured, but accepted only when the adjacent bone segments satisfy the deviation and observability checks (i.e. the live measurement of the bone segment lengths are close to their calibrated locked values AND they can be sufficiently observed)

Calibration must be done per session/person 

**Note**: End-users do not need to calibrate, as the data on which the model is trained is normalised, meaning the angles are dimensionless and the lengths are ratios

## Grasp classes
   * '0': no_pen 
   * '1': dynamic_tripod
   * '2': lateral_quadrupod
   * '3': transpalmar
   * '4': digital
   * '5': alternate_digital
   * '6': cross_thumb
   * '7': dynamic_quadrupod
   * '8': interdigital_brace
   * '9': lateral_tripod
   * 'a': static_quadrupod
   * 'b': static_tripod
   * 'c': thumb_tuck
   * 'd': thumb_wrap


## Machine learning and training sessions

1. Run grasp-camera.py, pressing ‘c’ to calibrate
2. To record data for a grasp:
    * Hold the grasp position
    * Press the corresponding key (0-4) as shown above to enter recording mode, keeping still for a few seconds 
    * Vary the orientation, distance from camera, pen, etc. between the bursts and record more (so that variations of the grasp can also be recognised)
    * Press the same key to stop
    * The measurements are only recorded (as a row) while at least 10 of the indicators are green/stable, in which case the rows are recorded at a frequency of 10Hz
    * The live counter counts the number of stable indicators, while the unstable/poor view landmarks can be seen in the program output - use these as a guide to adjust position
    * A session data counter also counts the number of rows of data recorded for a grasp class during the session - data logging will stop once the counter reaches 500 rows (to reduce bias in the data)
3. Aim for more than 300 rows per grasp class (check the counts with wc -l grasp_data/*.csv )
4. Quit the program, then run train_grasp.py to save the model 
5. Running the main program (grasp-camera.py) again, a live prediction of the grasp class will be displayed. Click ‘m’ to toggle the live inference.
6. Export the model for the web application by running export_model.py

