from sys import argv

# Assuming int16 is the required sadl format

word = "[INFO] id: "
stop_word = "[INFO] == end model loading =="
input_1 = open(argv[1], "r")
input_2 = open(argv[1], "r")
output = open(argv[2], "w")

model_num = str(argv[1].split("/")[-1]).split("_")[-1]

q = 11  # input
q_bias = 11
groups = 1

string = ""
i = 0
model_type = ""

temp = input_1.readlines()
for _idx, line in enumerate(temp):
    if ("_y_" in line) or line.endswith("_Y") or ("_c_" in line) or line.endswith("_C"):
        model_type = "LC_split"
        break
    else:
        model_type = "x0140"

content = input_2.readlines()
for idx, line in enumerate(content):
    i += 1
    if line.find(word) != -1:
        line_split = line.split(" ")
        id = line_split[2]
        name = line_split[5]
        if name == "Placeholder\n":
            string = string + id + " " + str(q) + " "
        elif name == "Conv2D\n":
            q_dynamic = 0
            if groups >= int(1):
                data_line = content[idx - 2]
                tensor_line = content[idx - 3]
                data = float(data_line.split(" ")[-1])
                for q_dynamic in range(0, 15):
                    if 2 ** q_dynamic > abs(data):
                        break
                q_upd = 15 - q_dynamic
                groups = 0
                if int(q) > 9:
                    string = string[0:-3] + str(q_upd) + " " + id + " 0 "
                else:
                    string = string[0:-2] + str(q_upd) + " " + id + " 0 "
            else:
                string = string + id + " 0 "
        elif name == "LeakyRelu\n" or name == "Concat\n" or name == "Add\n":
            id = id
        elif name == "BiasAdd\n":
            # Split model
            if (model_type == "LC_split") and content[idx + 1].find(
                "hidden_1_c_1"
            ) != -1:
                q_bias = 11
            elif (model_type == "LC_split") and content[idx + 1].find(
                "hidden_2_c_1"
            ) != -1:
                q_bias = 14
            elif (model_type == "LC_split") and content[idx + 1].find(
                "hidden_10_c_1"
            ) != -1:
                q_bias = 12
            elif (model_type == "LC_split") and content[idx + 1].find(
                "output_layer_C"
            ) != -1:
                q_bias = 13
            elif (model_type == "LC_split") and content[idx + 1].find(
                "hidden_1_y_1"
            ) != -1:
                q_bias = 11
            elif (model_type == "LC_split") and content[idx + 1].find(
                "hidden_3_y_1"
            ) != -1:
                q_bias = 12
            elif (model_type == "LC_split") and content[idx + 1].find(
                "output_layer_Y"
            ) != -1:
                q_bias = 13

            # X0140 model
            elif (model_type == "x0140") and content[idx + 1].find("hidden_2_1") != -1:
                q_bias = 12
            elif (model_type == "x0140") and content[idx + 1].find("hidden_10_1") != -1:
                q_bias = 13

            if True:
                q_upd = q_bias

                if int(q) > 9:
                    string = string[0:-3] + str(q_upd) + " "
                else:
                    string = string[0:-2] + str(q_upd) + " "

        else:
            if (name == "Const\n") and content[idx + 6].find("Concat") != -1:
                q_upd = 0
            else:
                q_upd = q
            string = string + id + " " + str(q_upd) + " "
            if name != "Const\n":
                print("Entered here for wrong name", name)
    elif line.find(stop_word) != -1:
        break
    else:
        grp_line = content[idx + 6]
        if grp_line.find("groups:") != -1:
            groups = int(grp_line.split(" ")[-1][:-1])

output.write(string)
input_1.close()
input_2.close()
output.close()
