import pandas as pd
import numpy as np
def apply_self_correction(data):

    corrected_data = data.copy()

    # Define predefined correction rules
    correction_rules = {
        'Items': 'Accessories'
    }

    # Apply correction rules
    corrected_data['product_group_name'] = (
        corrected_data['product_group_name']
        .replace(correction_rules)
    )

    # Identify corrected records
    changed_records = corrected_data[
        corrected_data['product_group_name'] !=
        data['product_group_name']
    ]

    print("\n--- Self-Correction Summary ---")
    print("Total Records:", len(data))
    print("Corrected Records:", len(changed_records))

    return corrected_data, changed_records