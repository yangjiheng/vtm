from sys import argv
from keras import models
import os


def print_model(model):
    for _idx, layer in enumerate(model.layers[1:]):
        wts = layer.get_weights()
        if len(wts) == 1 and wts != []:
            print(abs(wts[0]).max())
        elif len(wts) == 2 and wts != []:
            print(abs(wts[0]).max())
            print(abs(wts[1]).max())

    return


def max_weight(model):
    max_value = 0.0
    layer_name = ""
    for _idx, layer in enumerate(model.layers[1:]):
        wts = layer.get_weights()
        if len(wts) == 2 and wts != [] and layer.name != "output_layer":
            if max_value < abs(wts[0]).max():
                max_value = abs(wts[0]).max()
                layer_name = layer.name

        elif len(wts) == 1 and wts != []:
            if max_value < abs(wts[0]).max():
                max_value = abs(wts[0]).max()
                layer_name = layer.name

    return layer_name, max_value


def non_split_max_weight(model):
    max_value = 0.0
    layer_name = ""
    for _idx, layer in enumerate(model.layers[1:]):
        wts = layer.get_weights()
        if len(wts) == 2 and wts != []:
            if max_value < abs(wts[0]).max():
                max_value = abs(wts[0]).max()
                layer_name = layer.name

        elif len(wts) == 1 and wts != []:
            if max_value < abs(wts[0]).max():
                max_value = abs(wts[0]).max()
                layer_name = layer.name

        if layer.name == "hidden_1_y_1" or layer.name == "hidden_1_c_1":
            break

    return layer_name, max_value


def max_split_weight(model, y_flag, c_flag):
    max_value = 0.0
    layer_name = ""
    if y_flag is True and c_flag is True:
        return "Completed", 0.0
    elif y_flag is True and c_flag is False:
        for _idx, layer in enumerate(model.layers[1:]):
            if "_c_" not in layer.name:
                continue
            wts = layer.get_weights()
            if len(wts) == 2 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name

            elif len(wts) == 1 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name
    elif y_flag is False and c_flag is True:
        for _idx, layer in enumerate(model.layers[1:]):
            if "_y_" not in layer.name:
                continue
            wts = layer.get_weights()
            if len(wts) == 2 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name

            elif len(wts) == 1 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name
    else:
        for _idx, layer in enumerate(model.layers[1:]):
            if "_y_" not in layer.name and "_c_" not in layer.name:
                continue
            wts = layer.get_weights()
            if len(wts) == 2 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name

            elif len(wts) == 1 and wts != []:
                if max_value < abs(wts[0]).max():
                    max_value = abs(wts[0]).max()
                    layer_name = layer.name

    return layer_name, max_value


def max_bias(model):
    max_value = 0.0
    layer_name = ""
    for _idx, layer in enumerate(model.layers[1:]):
        wts = layer.get_weights()
        if (
            len(wts) == 2
            and wts != []
            and layer.name != "conv1"
            and layer.name != "output_layer"
        ):
            if max_value < abs(wts[1]).max():
                max_value = abs(wts[1]).max()
                layer_name = layer.name

    return layer_name, max_value


def mul_backward(model, prev_model, start_layer, end_layer, mul_factor, geo_mean):
    start = False
    layer_type = "x0140"
    if "_y_" in start_layer:
        layer_type = "_y_"
    elif "_c_" in start_layer:
        layer_type = "_c_"

    for _idx, layer in enumerate(model.layers[::-1]):
        if layer.name != start_layer and not start:
            continue
        elif layer.name == end_layer:
            break
        else:
            start = True
            wts = layer.get_weights()
        if layer.name == start_layer:
            wts[0] /= mul_factor
        elif layer.name != start_layer and (
            layer_type == "x0140" or layer_type in layer.name
        ):
            if len(wts) == 2:
                f_w = float(geo_mean / abs(wts[0]).max())
                if f_w >= mul_factor:
                    wts[0] *= mul_factor
                    wts[1] *= mul_factor
                    mul_factor = 1
                    layer.set_weights(wts)
                    break
                elif f_w < 1:
                    wts[1] *= mul_factor
                else:
                    wts[0] *= f_w
                    wts[1] *= mul_factor
                    mul_factor /= f_w
            elif len(wts) == 1:
                f = float(geo_mean / abs(wts[0]).max())
                if f >= mul_factor:
                    wts[0] *= mul_factor
                    mul_factor = 1
                    layer.set_weights(wts)
                    break
                elif f < 1:
                    continue
                else:
                    wts[0] *= f
                    mul_factor /= f

        layer.set_weights(wts)

        if mul_factor == 1:
            break
    if mul_factor != 1 and layer.name == end_layer:
        model.set_weights(prev_model.get_weights())
        return mul_factor, False

    return 1, True


def mul_forward(model, prev_model, start_layer, end_layer, div_factor, geo_mean):
    start = False
    layer_type = "x0140"
    if "_y_" in start_layer:
        layer_type = "_y_"
    elif "_c_" in start_layer:
        layer_type = "_c_"

    for _idx, layer in enumerate(model.layers[1:]):
        if layer.name != start_layer and not start:
            continue
        elif layer.name == end_layer:
            break
        else:
            start = True
            wts = layer.get_weights()
        if layer.name == start_layer:
            wts[0] /= div_factor
            if len(wts) == 2:
                wts[1] /= div_factor
        elif layer.name != start_layer and (
            layer_type == "x0140" or layer_type in layer.name
        ):
            if len(wts) == 2:
                f_w = float(geo_mean / abs(wts[0]).max())
                if f_w >= div_factor:
                    wts[0] *= div_factor
                    div_factor = 1
                    layer.set_weights(wts)
                    break
                elif f_w < 1:
                    wts[1] /= div_factor
                else:
                    wts[0] *= f_w
                    div_factor /= f_w
                    wts[1] /= div_factor
            elif len(wts) == 1:
                f = float(geo_mean / abs(wts[0]).max())
                if f >= div_factor:
                    wts[0] *= div_factor
                    div_factor = 1
                    layer.set_weights(wts)
                    break
                elif f < 1:
                    continue
                else:
                    wts[0] *= f
                    div_factor /= f

        layer.set_weights(wts)

        if div_factor == 1:
            break
    if div_factor != 1 and layer.name == end_layer:
        model.set_weights(prev_model.get_weights())
        return div_factor, False

    return 1, True


if __name__ == "__main__":

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    model = models.load_model(argv[1], compile=False)
    prev_model = models.load_model(argv[1], compile=False)
    out_model_path = argv[2]

    model_type = ""

    for _idx, layer in enumerate(model.layers[1:]):
        if (
            ("_y_" in layer.name)
            or layer.name.endswith("_Y")
            or layer.name.endswith("_y")
            or ("_c_" in layer.name)
            or layer.name.endswith("_C")
            or layer.name.endswith("_c")
        ):
            model_type = "LC_split"
            break
        else:
            model_type = "x0140"

    if model_type == "LC_split":
        layer_prod = 1.0
        layer_prod_y = 1.0
        layer_prod_c = 1.0
        layer_count = 0
        layer_count_y = 0
        layer_count_c = 0
        bias_limit = 2 ** (15 - 11)
        y_flag = False
        c_flag = False
        limit_1x1 = 1.0
        limit_3x1_1x3 = 1.0
        div_factor = 1.0

        # print_model(model)

        # first loop through model
        for _idx, layer in enumerate(model.layers[1:]):
            wts = layer.get_weights()
            layer_y = 0
            layer_c = 0

            if "_y_" in layer.name:
                layer_y = 1
            elif "_c_" in layer.name:
                layer_c = 1

            if wts != [] and layer_y == 1:
                layer_prod_y *= abs(wts[0]).max()
                layer_count_y += 1
            elif wts != [] and layer_c == 1:
                layer_prod_c *= abs(wts[0]).max()
                layer_count_c += 1
            elif (
                wts != []
                and layer_y == 0
                and layer_c == 0
                and not (layer.name.endswith("Y") or layer.name.endswith("C"))
            ):
                layer_prod *= abs(wts[0]).max()
                layer_count += 1

        geo_mean_y = layer_prod_y ** (1 / layer_count_y)
        geo_mean_c = layer_prod_c ** (1 / layer_count_c)
        geo_mean = layer_prod ** (1 / layer_count)

        print("Non-split Geo mean :", geo_mean)
        print("Luma Geo Mean : ", geo_mean_y)
        print("Chroma Geo Mean : ", geo_mean_c)

        start_layer, max_value = non_split_max_weight(model)
        prev_max_value = 0

        while True:
            prev_model.set_weights(model.get_weights())
            factor = float(max_value / geo_mean)

            if factor <= 1:
                break

            first_layer = ""
            last_layer = "hidden_0_3d"

            mul_fac, result = mul_forward(
                model, prev_model, start_layer, last_layer, factor, geo_mean
            )
            if not result:
                div_fac, result = mul_backward(
                    model, prev_model, start_layer, first_layer, factor, geo_mean
                )
                if not result:
                    if mul_fac > div_fac:
                        factor /= mul_fac
                        _, result = mul_backward(
                            model,
                            prev_model,
                            start_layer,
                            first_layer,
                            factor,
                            geo_mean,
                        )
                    elif mul_fac < div_fac:
                        factor /= div_fac
                        _, result = mul_forward(
                            model, prev_model, start_layer, last_layer, factor, geo_mean
                        )

                    if not result:
                        print_model(model)
                        print("Error cannot reduce", start_layer, max_value)
                        break

            start_layer, max_value = non_split_max_weight(model)

            if prev_max_value == max_value:
                print("Non-split Normalization Complete:")
                break

            prev_max_value = max_value

        # weight normalization
        start_layer, max_value = max_split_weight(model, y_flag, c_flag)
        prev_max_value = 0

        while True:
            if "_y_" in start_layer:

                prev_model.set_weights(model.get_weights())
                factor = float(max_value / geo_mean_y)

                if factor <= 1:
                    break

                first_layer = "hidden_0_3d"
                last_layer = "hidden_10_c_3d"

                mul_fac, result = mul_forward(
                    model, prev_model, start_layer, last_layer, factor, geo_mean_y
                )
                if not result:
                    div_fac, result = mul_backward(
                        model, prev_model, start_layer, first_layer, factor, geo_mean_y
                    )
                    if not result:
                        if mul_fac > div_fac:
                            factor /= mul_fac
                            _, result = mul_backward(
                                model,
                                prev_model,
                                start_layer,
                                first_layer,
                                factor,
                                geo_mean_y,
                            )
                        elif mul_fac < div_fac:
                            factor /= div_fac
                            _, result = mul_forward(
                                model,
                                prev_model,
                                start_layer,
                                last_layer,
                                factor,
                                geo_mean_y,
                            )

                        if not result:
                            print_model(model)
                            print("Error cannot reduce", start_layer, max_value)
                            break

                start_layer, max_value = max_split_weight(model, y_flag, c_flag)

                if prev_max_value == max_value:
                    print("Y Normalization Complete:")
                    y_flag = True

                prev_max_value = max_value

            elif "_c_" in start_layer:

                prev_model.set_weights(model.get_weights())
                factor = float(max_value / geo_mean_c)

                if factor <= 1:
                    break

                first_layer = "hidden_1_y_1"
                last_layer = "output_layer_Y"

                mul_fac, result = mul_forward(
                    model, prev_model, start_layer, last_layer, factor, geo_mean_c
                )
                if not result:
                    div_fac, result = mul_backward(
                        model, prev_model, start_layer, first_layer, factor, geo_mean_c
                    )
                    if not result:
                        if mul_fac > div_fac:
                            factor /= mul_fac
                            _, result = mul_backward(
                                model,
                                prev_model,
                                start_layer,
                                first_layer,
                                factor,
                                geo_mean_c,
                            )
                        elif mul_fac < div_fac:
                            factor /= div_fac
                            _, result = mul_forward(
                                model,
                                prev_model,
                                start_layer,
                                last_layer,
                                factor,
                                geo_mean_c,
                            )

                        if not result:
                            print_model(model)
                            print("Error cannot reduce", start_layer, max_value)
                            break

                start_layer, max_value = max_split_weight(model, y_flag, c_flag)

                if prev_max_value == max_value:
                    print("C Normalization Complete")
                    c_flag = True

                prev_max_value = max_value

            elif start_layer == "Completed":
                # print_model(model)
                break

        # bias normalization
        start_layer, max_value = max_bias(model)
        prev_max_value = 0

        while max_value >= bias_limit:

            prev_model.set_weights(model.get_weights())

            factor = float(max_value / bias_limit)
            if factor <= 1:
                print("\nBias Normalization Complete:")
                break
            first_layer = "conv1"
            last_layer = "output_layer"

            result = mul_forward(
                model, prev_model, start_layer, last_layer, factor, bias_limit
            )
            if not result:
                result = mul_backward(
                    model, prev_model, start_layer, first_layer, factor, bias_limit
                )
                if not result:
                    print_model(model)
                    print("Error cannot reduce", start_layer, max_value)
                    break

            start_layer, max_value = max_bias(model)

            if max_value == bias_limit:
                print("\nBias Normalization Complete:")
                # print_model(model)
                break

            prev_max_value = max_value

    elif model_type == "x0140":
        layer_prod = 1.0
        layer_count = 0
        bias_limit = 2 ** (15 - 11)

        # print_model(model)

        # first loop through model
        for _idx, layer in enumerate(model.layers[1:]):
            wts = layer.get_weights()
            if layer.name == "output_layer":
                continue

            if wts != []:
                layer_prod *= abs(wts[0]).max()
                layer_count += 1

        geo_mean = layer_prod ** (1 / layer_count)

        print("Geo Mean : ", geo_mean)

        # weight normalization
        start_layer, max_value = max_weight(model)
        prev_max_value = 0

        while max_value >= geo_mean:

            prev_model.set_weights(model.get_weights())
            factor = float(max_value / geo_mean)
            if factor <= 1:
                break
            first_layer = ""
            last_layer = "output_layer"

            mul_fac, result = mul_forward(
                model, prev_model, start_layer, last_layer, factor, geo_mean
            )
            if not result:
                div_fac, result = mul_backward(
                    model, prev_model, start_layer, first_layer, factor, geo_mean
                )
                if not result:
                    if mul_fac > div_fac:
                        factor /= mul_fac
                        _, result = mul_backward(
                            model,
                            prev_model,
                            start_layer,
                            first_layer,
                            factor,
                            geo_mean,
                        )
                    elif mul_fac < div_fac:
                        factor /= div_fac
                        _, result = mul_forward(
                            model, prev_model, start_layer, last_layer, factor, geo_mean
                        )

                    if not result:
                        print_model(model)
                        print("Error cannot reduce", start_layer, max_value)
                        break

            start_layer, max_value = max_weight(model)

            if prev_max_value == max_value:
                print("Weight Normalization Complete:")
                # print_model(model)
                break

            prev_max_value = max_value

        # bias normalization
        start_layer, max_value = max_bias(model)
        prev_max_value = 0

        while max_value >= bias_limit:

            prev_model.set_weights(model.get_weights())

            factor = float(max_value / bias_limit)
            if factor <= 1:
                print("Bias Normalization Complete:")
                break
            first_layer = "conv1"
            last_layer = "output_layer"

            result = mul_forward(
                model, prev_model, start_layer, last_layer, factor, bias_limit
            )
            if not result:
                result = mul_backward(
                    model, prev_model, start_layer, first_layer, factor, bias_limit
                )
                if not result:
                    print_model(model)
                    print("Error cannot reduce", start_layer, max_value)
                    break

            start_layer, max_value = max_bias(model)

            if max_value == bias_limit:
                print("Bias Normalization Complete:")
                # print_model(model)
                break

            prev_max_value = max_value

    # model saved
    model.save(out_model_path)
