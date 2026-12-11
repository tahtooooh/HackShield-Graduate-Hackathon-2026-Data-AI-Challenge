"""Fixed historical fraud inputs shared by fitting and inference."""

TARGET = "FraudFound_P"
# Use claim and policy fields available near intake. Omit IDs, demographics
# and handling fields whose availability at intake is uncertain.
FEATURES = [
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "Make",
    "AccidentArea",
    "DayOfWeekClaimed",
    "MonthClaimed",
    "WeekOfMonthClaimed",
    "Fault",
    "PolicyType",
    "VehicleCategory",
    "VehiclePrice",
    "Deductible",
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AgeOfVehicle",
    "BasePolicy",
]
NUMERIC = {"WeekOfMonth", "WeekOfMonthClaimed", "Deductible"}
