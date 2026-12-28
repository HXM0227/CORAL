"""Localized workbook labels accepted alongside English field names."""
LABELS = {
    "\u6570\u636e\u65f6\u95f4": "timestamp",
    "\u603b\u7535\u538b": "total_voltage",
    "\u603b\u7535\u6d41": "total_current",
    "\u8f66\u901f": "vehicle_speed",
    "\u8f66\u8f86\u72b6\u6001": "vehicle_status",
    "\u5145\u7535\u72b6\u6001": "charging_status",
    "\u8fd0\u884c\u6a21\u5f0f": "operating_mode",
    "\u6700\u9ad8\u6e29\u5ea6\u503c": "maximum_temperature",
    "\u6700\u4f4e\u6e29\u5ea6\u503c": "minimum_temperature",
    "\u6700\u9ad8\u62a5\u8b66\u7b49\u7ea7": "highest_alarm_level",
    "\u8f66\u8f86\u6570\u636e": "Vehicle",
    "\u9a71\u52a8\u7535\u673a\u6570\u636e": "Motor",
    "\u9a71\u52a8\u7535\u673a\u5e8f\u53f7": "motor_index",
    "\u9a71\u52a8\u7535\u673a\u8f6c\u901f": "motor_rpm",
    "\u9a71\u52a8\u7535\u673a\u8f6c\u77e9": "motor_torque_nm",
    "\u53ef\u5145\u7535\u50a8\u80fd\u5b50\u7cfb\u7edf\u53f7": "storage_index",
    "\u53ef\u5145\u7535\u50a8\u80fd\u6e29\u5ea6\u63a2\u9488\u4e2a\u6570": "temperature_probe_count",
    "\u53ef\u5145\u7535\u50a8\u80fd\u5b50\u7cfb\u7edf\u5404\u6e29\u5ea6\u63a2\u9488\u68c0\u6d4b\u5230\u7684\u6e29\u5ea6\u503c": "probe_temperatures",
    "\u5355\u4f53\u7535\u6c60\u603b\u6570": "cell_count",
    "\u672c\u5e27\u8d77\u59cb\u7535\u6c60\u5e8f\u53f7": "first_cell_index",
    "\u672c\u5e27\u5355\u4f53\u7535\u6c60\u603b\u6570": "frame_cell_count",
    "\u5355\u4f53\u7535\u6c60\u7535\u538b": "cell_voltages",
    "\u71c3\u6599\u6d88\u8017\u7387": "fuel_consumption_rate",
    "\u53ef\u5145\u7535\u50a8\u80fd\u88c5\u7f6e\u6570\u636e": "Energy storage",
    "\u8f66\u8f86ID": "vehicle_identifier",
    "\u8f66\u8f86\u7f16\u53f7": "vehicle_number"
}

def normalize(label):
    if not isinstance(label, str):
        return label
    return LABELS.get(label, label.replace("\u62a5\u8b66", "alarm").replace("\u6545\u969c", "fault"))


def sheet_for(workbook, name):
    matches = [sheet for sheet in workbook.worksheets if normalize(sheet.title) == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one sheet named {name}")
    return matches[0]
