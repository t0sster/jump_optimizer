from dataclasses import dataclass


@dataclass(frozen=True)
class MotorSpec:
    name: str
    rated_torque_nm: float

MOTORS = [
    MotorSpec("AKA10-9 KV60", 18.0),
    MotorSpec("AK10-9 V3.0 KV60", 18.0),
    MotorSpec("AK10-9 V2.0 KV60", 18.0),
    MotorSpec("AK60-39 V3.0 KV80", 24.0),
    MotorSpec("AK80-64 KV80", 48.0),
    MotorSpec("AKH70-16 V1.0 KV41", 26.0),
    MotorSpec("AKH70-48 V1.0 KV41", 74.0),
]