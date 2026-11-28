
class FitBitFiles:
    FILE_2003_2004 = "data/raw/paxraw_c.xpt"
    FILE_2005_2006 = "data/raw/paxraw_d.xpt"

class FitBitColumns:
    ID = "SEQN"
    RELIABILITY = "PAXSTAT"
    CALIBRATION = "PAXCAL"
    DAY = "PAXDAY"
    MINS_INDEX = "PAXN"
    HOUR = "PAXHOUR"
    MINUTE = "PAXMINUT"
    INTENSITY = "PAXINTEN"
    INTERVAL_GROUP = "interval_group"
    WEAR_FLAG = "wear_flag"
    ATTENTION_FLAG = "attention_flag"
    WEAR_TIME = "wear_time"
    INTENSITY_MEAN = "intensity_mean"

class DemoFiles:
    FILE_2003_2004 = "data/raw/DEMO_C.xpt"
    FILE_2005_2006 = "data/raw/DEMO_D.xpt"

    
class Predictor:
    AGE = "RIDAGEYR"