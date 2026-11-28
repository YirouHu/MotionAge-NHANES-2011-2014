# Data
- Fitbit Data. PAXRAW_C (2003-2004) and PAXRAW_D (2005-2006): 
    - [2003-2004 Documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/PAXRAW_C.htm); [Data Download](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/PAXRAW_C.zip)
    - [2005-2006 Documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/PAXRAW_D.htm); [Data Download](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/PAXRAW_D.zip)
- Demographic data
    - [2003-2004 Documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/DEMO_C.htm); [Data Download](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2003/DataFiles/DEMO_C.xpt)
    - [2005-2006 Documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/DEMO_D.htm); [Data Download](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/DEMO_D.xpt)

## PAXRAW_C Dataset Overview
### What This Dataset Is

It’s a minute-by-minute accelerometer dataset collected by the National Health and Nutrition Examination Survey (NHANES) between 2003–2004.
Each participant (age 6+) wore an ActiGraph AM-7164 accelerometer on their right hip for 7 consecutive days to objectively measure physical activity intensity.

This dataset (PAXRAW_C.xpt) contains over 72 million minute-level observations, making it one of the earliest large-scale objective physical activity datasets in the U.S.


### How Data Was Collected
- Device: ActiGraph AM-7164 (uniaxial accelerometer)
- Epoch: 1-minute intervals (each “epoch” records one intensity count)
- Wear Period: 7 days → up to 10,080 records per person (1440 min × 7 days)
- Placement: Right hip via elastic belt
- Limitations:
	- Not waterproof (no swimming/water aerobics)
	- Underestimates non-locomotor or upper-body activities (e.g., rowing, cycling)
	- Not worn during sleep

### Key Variables

| Variable | Description | Example Values |
|----------|-------------|----------------|
| SEQN | Unique respondent ID | 10001, 10002… |
| PAXSTAT | Data reliability flag | 1 = reliable, 2 = questionable |
| PAXCAL | Calibration status of device | 1 = yes, 2 = no, 9 = don't know |
| PAXDAY | Day of the week | 1 = Sun … 7 = Sat |
| PAXN | Sequential minute index (1–10,080) | 1 = minute 1, 1440 = end of Day 1 |
| PAXHOUR | Hour of day (0–23) | 0 = midnight |
| PAXMINUT | Minute of hour (0–59) | 0, 15, 30, 45… |
| PAXINTEN | Intensity count per minute (0–32767) | Higher = more movement |
