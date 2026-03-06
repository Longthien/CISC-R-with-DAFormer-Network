input_file = "/home/ubuntu/SITC/DAFormer/configs/splits/oem/val.txt"
output_file = "/home/ubuntu/SITC/DAFormer/configs/splits/val.txt"

with open(input_file, "r") as fin, open(output_file, "w") as fout:
    for line in fin:
        cols = line.strip().split()
        if cols:
            fout.write(cols[0] + "\n")
