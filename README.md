## Calibration and measurements
1. Manually measure middle finger with ruler and input reference value 
2. Press 'c' to start 6s calibration with MediaPipe to measure the bone segment lengths and lock the values (First 3 values printed, with ‘verified’ tag, display the calibrated and locked lengths of the fingers, which will remain constant throughout the session)
3. Pose varying lengths (i.e. GRID GAP (4-8) and var1-7) are measured continuously, as they will change depending on pose
4. Angles measured, but accepted only when the adjacent bone segments satisfy the deviation and observability checks (i.e. the live measurement of the bone segment lengths are close to their calibrated locked values AND they can be sufficiently observed)

Calibration must be done per session/person 

## Machine learning and training sessions
\begin{itemize}\item[1.] Run grasp-camera.py, pressing 'c' to calibrate
\item[2.] To record data for a grasp:
\begin{itemize}
\item[a.] Hold the grasp position
\item[b.] Press the corresponding key (0-4) as shown above to enter recording mode, keeping still for a few seconds
\item[c.] Vary the orientation, distance from camera, pen, etc. between the bursts and record more (so that variations of the grasp can also be recognised)
\item[d.] Press the same key to stop
\item[e.] The measurements are only recorded (as a row) while all the indicators are green/stable
\end{itemize}
\item[3.] Aim for more than 300 rows per grasp class (check the counts with wc -l grasp_data/*.csv )
\item[4.] Quit the program, then run train_grasp.py to save the model
\item[5.] Running the main program (grasp-camera.py) again, a live prediction of the grasp class will be displayed. Click 'm' to toggle the live inference.
\end{itemize}