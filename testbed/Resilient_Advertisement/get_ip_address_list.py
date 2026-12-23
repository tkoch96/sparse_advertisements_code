import os
import json
import csv
import pprint

ATLAS_API_KEY = os.environ.get("RIPE_ATLAS_API_KEY", "")
data_to_write = [["Probe_ID", "Probe_IPv4_Address", "Country_Code", "ASN_v4"]]


def get_probe_addresses(filename):
    file_path = "csv_files/active_probes.csv"
    with open(filename, "r") as file:
        data = json.load(file)
    
    for i in range(0, len(data["objects"])):
        if(data["objects"][i]["address_v4"] != None and data["objects"][i]["status_name"] == 'Connected'):
            data_to_write.append([data["objects"][i]["id"], data["objects"][i]["address_v4"], data["objects"][i]["country_code"], data["objects"][i]["asn_v4"]])
    with open(file_path, mode = 'w', newline = '') as file:
        writer = csv.writer(file)
        writer.writerows(data_to_write)
    print("Data written successfully")
    
    
    
if __name__ == "__main__":
    get_probe_addresses("20240401.csv")