import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import DepthwiseConv2D
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.layers import Input
from tensorly.decomposition import parafac
import numpy as np


class modelParamsError(Exception):
    """Error in model params"""

    pass


def weighted_MSE_1211(y_true, y_pred):
    mse = tf.keras.losses.MeanSquaredError()
    loss_y = mse(y_pred[:, :, :, 0:4], y_true[:, :, :, 0:4])
    loss_cb = mse(y_pred[:, :, :, 4], y_true[:, :, :, 4])
    loss_cr = mse(y_pred[:, :, :, 5], y_true[:, :, :, 5])

    loss = 12 * loss_y + loss_cb + loss_cr
    return loss


def weighted_MSE_411(y_true, y_pred):
    mse = tf.keras.losses.MeanSquaredError()
    loss_y = mse(y_pred[:, :, :, 0:4], y_true[:, :, :, 0:4])
    loss_cb = mse(y_pred[:, :, :, 4], y_true[:, :, :, 4])
    loss_cr = mse(y_pred[:, :, :, 5], y_true[:, :, :, 5])

    loss = 4 * loss_y + loss_cb + loss_cr
    return loss


def weighted_MSE_loss_default(y_true, y_pred):
    mse = tf.keras.losses.MeanSquaredError()
    loss_y = mse(y_pred[:, :, :, 0:4], y_true[:, :, :, 0:4])
    loss_cb = mse(y_pred[:, :, :, 4], y_true[:, :, :, 4])
    loss_cr = mse(y_pred[:, :, :, 5], y_true[:, :, :, 5])

    loss = 12 * loss_y + loss_cb + loss_cr
    return loss


class InpVal_model:
    def __init__(self):
        self.input_shape = (72, 72, 10)

    def create_model(self):
        input = Input(shape=self.input_shape, name="input")
        input_sliced = input[:, 4:68, 4:68, 0:6]
        model = Model(inputs=input, outputs=input_sliced)
        opt = keras.optimizers.Adam()
        model.compile(
            optimizer=opt,
            loss=weighted_MSE_loss_default,
            experimental_run_tf_function=False,
        )
        return model


class X0140_model:
    def __init__(self, model_params, training=False, training_params=None):

        # compile the model if training is True
        self.training = training
        # Number of large activation channels
        self.M = model_params["M"]
        # Number of channels out of hidden layer
        self.K = model_params["K"]
        # Number of hidden layers
        self.N = model_params["N"]

        # input shape to network
        self.input_shape = (72, 72, 10)

        # Ouput number of channles, will differ based on whether
        # Luma only Model
        # Chroma only Model
        # Combined Model
        if (model_params["luma_output"]) and (model_params["chroma_output"]):
            self.num_output_channels = 6
        elif (model_params["luma_output"]) and (not model_params["chroma_output"]):
            self.num_output_channels = 4
        elif (not model_params["luma_output"]) and (model_params["chroma_output"]):
            self.num_output_channels = 2
        else:
            raise modelParamsError("Luma and Chroma Output atleast one should be True")

        if training:
            if "learning_rate" in training_params:
                self.lR = training_params["learning_rate"]
            else:
                self.lR = None

        # Model file from which weights need to be initialized
        # Valid only for CP and baseline network
        if "ref_model" in model_params:
            self.ref_model_file = model_params["ref_model"]
            if "ref_model_type" in model_params:
                self.ref_model_type = model_params["ref_model_type"]
            else:
                raise modelParamsError(
                    "ref_model_type is required when ref_model is given"
                )

        else:
            self.ref_model_file = ""

        # Paramete for Relu activation layers in the network
        self.alpha = 0.2
        self.CP_layer_cfg = {}
        self.DSC_layer_cfg = {}

        if "CP_layers" in model_params:
            self.CP_layer_cfg = model_params["CP_layers"]
            self.CP_layer_cfg = {int(k): int(v) for k, v in self.CP_layer_cfg.items()}

        if "DSC_layers" in model_params:
            self.DSC_layer_cfg = model_params["DSC_layers"]

        if len(list(set(self.CP_layer_cfg.keys()) & set(self.DSC_layer_cfg))):
            raise modelParamsError("Hidden layers cannot be both CP and DSC")
            # print("Hidden layers cannot be both CP and DSC")
        # return None

    def hidden_layer(self, idx, input, weights=None):

        layer1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_" + str(idx) + "_1")
        x = layer1(input)
        if weights is not None:
            layer1.set_weights(weights[0])

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + str(idx))(x)
        layer2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_" + str(idx) + "_2")
        x = layer2(x)

        if weights is not None:
            layer2.set_weights(weights[1])

        layer3 = Conv2D(
            filters=self.K,
            kernel_size=3,
            padding="same",
            name="hidden_" + str(idx) + "_3",
        )
        out = layer3(x)

        if weights is not None:
            layer3.set_weights(weights[2])

        return out

    def hidden_layer_CP(self, idx, input, last_layer, wts=None, wts_prev=None):

        wts_for_next = None

        R = self.CP_layer_cfg[idx]

        layer1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_" + str(idx) + "_1")
        x = layer1(input)

        if wts is not None:
            if wts_prev is None:
                layer1.set_weights(wts[0])
            else:
                b_prev = wts_prev[1].reshape(-1, 1)
                prev_wt_matrix = np.moveaxis(wts_prev[0][0, 0, :, :], 0, 1)
                cur_wt_matrix = np.moveaxis(wts[0][0][0, 0, :, :], 0, 1)
                b_cur = wts[0][1].reshape(-1, 1)

                wts_prod = np.matmul(cur_wt_matrix, prev_wt_matrix)
                bias_fuse = np.add(np.matmul(cur_wt_matrix, b_prev), b_cur)

                wt_matrix = np.moveaxis(wts_prod, 0, 1)
                layer1.set_weights(
                    [wt_matrix[np.newaxis, np.newaxis, :, :], bias_fuse.flatten()]
                )

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + str(idx))(x)

        layer2 = Conv2D(filters=R, kernel_size=1, name="hidden_" + str(idx) + "_2")
        x = layer2(x)

        if wts is not None:
            cp_factors = parafac(
                np.moveaxis(wts[2][0], 2, 0), R, n_iter_max=10000, linesearch=True
            )

            cur_wt_matrix = np.moveaxis(cp_factors[1][0], 0, 1)
            prev_wt_matrix = np.moveaxis(wts[1][0][0, 0, :, :], 0, 1)

            b_prev = wts[1][1].reshape(-1, 1)
            b_cur = np.matmul(cur_wt_matrix, b_prev)

            wts_prod = np.matmul(cur_wt_matrix, prev_wt_matrix)
            wt_matrix = np.moveaxis(wts_prod, 0, 1)
            layer2.set_weights(
                [wt_matrix[np.newaxis, np.newaxis, :, :], b_cur.flatten()]
            )

        # Grouped convolution is not cupported currenlty on tesnorflow CPU
        # Separable convolutions are realized using Grouped convlution to make training faster,
        # as Separable convolution layers are sub optimally implemented in CUDA gpu
        #
        if tf.test.is_gpu_available():
            layer3b = Conv2D(
                filters=R,
                kernel_size=(3, 1),
                use_bias=False,
                groups=R,
                padding="same",
                name="hidden_" + str(idx) + "_3b",
            )
            x = layer3b(x)
            layer3c = Conv2D(
                filters=R,
                kernel_size=(1, 3),
                use_bias=False,
                groups=R,
                padding="same",
                name="hidden_" + str(idx) + "_3c",
            )
            x = layer3c(x)

            if wts is not None:
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, np.newaxis, :]])
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, np.newaxis, :]])
        else:
            layer3b = DepthwiseConv2D(
                kernel_size=(3, 1),
                use_bias=False,
                padding="same",
                name="hidden_" + str(idx) + "_3b",
            )
            x = layer3b(x)
            layer3c = DepthwiseConv2D(
                kernel_size=(1, 3),
                use_bias=False,
                padding="same",
                name="hidden_" + str(idx) + "_3c",
            )
            x = layer3c(x)

            if wts is not None:
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, :, np.newaxis]])
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, :, np.newaxis]])

        if last_layer:
            layer3d = Conv2D(
                filters=self.K, kernel_size=1, name="hidden_" + str(idx) + "_3d"
            )
            x = layer3d(x)

            if wts is not None:
                layer3d.set_weights(
                    [
                        np.moveaxis(cp_factors[1][3], 0, 1)[
                            np.newaxis, np.newaxis, :, :
                        ],
                        wts[2][1],
                    ]
                )

        else:
            if wts is not None:
                wts_for_next = [
                    np.moveaxis(cp_factors[1][3], 0, 1)[np.newaxis, np.newaxis, :, :],
                    wts[2][1],
                ]
        return x, wts_for_next

    def hidden_layer_DSC(self, idx, input, weights=None):

        layer1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_" + str(idx) + "_1")
        x = layer1(input)
        if weights is not None:
            layer1.set_weights(weights[0])

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + str(idx))(x)
        layer2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_" + str(idx) + "_2")
        x = layer2(x)

        if weights is not None:
            layer2.set_weights(weights[1])

        if tf.test.is_gpu_available():
            layer3_a = Conv2D(
                filters=self.K,
                kernel_size=(3, 3),
                groups=self.K,
                padding="same",
                name="hidden_" + str(idx) + "_3a",
            )
        else:
            layer3_a = DepthwiseConv2D(
                kernel_size=(3, 3), padding="same", name="hidden_" + str(idx) + "_3a"
            )

        x = layer3_a(x)

        layer3_b = Conv2D(
            filters=self.K,
            kernel_size=1,
            padding="same",
            name="hidden_" + str(idx) + "_3b",
        )
        out = layer3_b(x)

        return out

    def create_x140_model_from_ref(self):

        ref_model = keras.models.load_model(self.ref_model_file, compile=False)
        ref_layer_name = []
        ref_model_wts = []
        for layer in ref_model.layers:
            if len(layer.get_weights()) > 0:
                ref_layer_name.append(layer.name)
                ref_model_wts.append(layer.get_weights())

        last_wt_idx = 0
        input = Input(shape=self.input_shape, name="input_1")

        conv1 = Conv2D(filters=self.M, kernel_size=3, padding="same", name="conv1")
        x = conv1(input)

        conv1.set_weights(
            ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()
        )
        last_wt_idx = last_wt_idx + 1

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_pre")(x)

        # first hidden layer has slightly different strcture
        hidden_0_1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_0_1")
        x = hidden_0_1(x)
        hidden_0_1.set_weights(
            ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()
        )
        last_wt_idx = last_wt_idx + 1

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_0")(x)
        if 0 in self.CP_layer_cfg:
            R = self.CP_layer_cfg[0]
            hidden_0_2 = Conv2D(filters=R, kernel_size=1, name="hidden_0_2")
            x = hidden_0_2(x)
            wts_prev = np.moveaxis(ref_model_wts[last_wt_idx][0][0, 0, :, :], 0, 1)
            bias_prev = ref_model_wts[last_wt_idx][1]
            last_wt_idx = last_wt_idx + 1

            cp_factors = parafac(
                np.moveaxis(ref_model_wts[last_wt_idx][0], 2, 0),
                rank=R,
                n_iter_max=10000,
                linesearch=True,
            )

            cur_wt_matrix = np.moveaxis(cp_factors[1][0], 0, 1)

            wts_cur = np.moveaxis(np.matmul(cur_wt_matrix, wts_prev), 0, 1)[
                np.newaxis, np.newaxis, :, :
            ]
            bias_cur = np.matmul(cur_wt_matrix, bias_prev.reshape(-1, 1)).flatten()

            hidden_0_2.set_weights([wts_cur, bias_cur])
        else:
            hidden_0_2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_0_2")
            x = hidden_0_2(x)

            hidden_0_2.set_weights(
                ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()
            )
            last_wt_idx = last_wt_idx + 1

        if 0 in self.CP_layer_cfg:
            R = self.CP_layer_cfg[0]
            cp_factors = parafac(
                np.moveaxis(
                    ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()[0],
                    2,
                    0,
                ),
                rank=R,
                n_iter_max=10000,
                linesearch=True,
            )

            if tf.test.is_gpu_available():
                layer3b = Conv2D(
                    filters=R,
                    kernel_size=(3, 1),
                    use_bias=False,
                    groups=R,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, np.newaxis, :]])

                layer3c = Conv2D(
                    filters=R,
                    kernel_size=(1, 3),
                    use_bias=False,
                    groups=R,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, np.newaxis, :]])

            else:
                layer3b = DepthwiseConv2D(
                    kernel_size=(3, 1),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, :, np.newaxis]])

                layer3c = DepthwiseConv2D(
                    kernel_size=(1, 3),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, :, np.newaxis]])

            w_prev = [
                np.moveaxis(cp_factors[1][3], 0, 1)[np.newaxis, np.newaxis, :, :],
                ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()[1],
            ]
        elif 0 in self.DSC_layer_cfg:

            if tf.test.is_gpu_available():
                layer3a = Conv2D(
                    filters=self.K,
                    kernel_size=(3, 3),
                    groups=self.K,
                    padding="same",
                    name="hidden_0" + "_3a",
                )
            else:
                layer3a = DepthwiseConv2D(
                    kernel_size=(3, 3), padding="same", name="hidden_0" + "_3a"
                )

            x = layer3a(x)

            layer3b = Conv2D(
                filters=self.K, kernel_size=1, padding="same", name="hidden_0" + "_3b"
            )
            x = layer3b(x)

        else:

            hidden_0_3 = Conv2D(
                filters=self.K, kernel_size=3, padding="same", name="hidden_0_3"
            )
            x = hidden_0_3(x)
            hidden_0_3.set_weights(
                ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()
            )

        last_wt_idx = last_wt_idx + 1

        for idx in range(1, self.N):
            wts = []
            wts.append(ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights())
            wts.append(
                ref_model.get_layer(ref_layer_name[last_wt_idx + 1]).get_weights()
            )
            wts.append(
                ref_model.get_layer(ref_layer_name[last_wt_idx + 2]).get_weights()
            )

            if idx in self.CP_layer_cfg:
                last_layer = False
                if idx == (self.N - 1):
                    last_layer = True
                x, w_prev = self.hidden_layer_CP(
                    idx, x, last_layer, wts=wts, wts_prev=w_prev
                )
            elif idx in self.DSC_layer_cfg:
                x = self.hidden_layer_DSC(idx, x, wts)
            else:
                x = self.hidden_layer(idx, x, wts)

            last_wt_idx = last_wt_idx + 3

        output_layer = Conv2D(
            filters=self.num_output_channels,
            kernel_size=3,
            padding="same",
            name="output_layer",
        )
        x = output_layer(x)
        output_layer.set_weights(
            ref_model.get_layer(ref_layer_name[last_wt_idx]).get_weights()
        )
        last_wt_idx = last_wt_idx + 1

        res_sliced = x[:, 4:68, 4:68, 0:6]
        input_sliced = input[:, 4:68, 4:68, 0:6]

        output = Add(name="add")([res_sliced, input_sliced])

        model = Model(inputs=input, outputs=output)

        if self.training:
            if self.lR:
                opt = keras.optimizers.Adam(learning_rate=self.lR)
            else:
                opt = keras.optimizers.Adam()

            model.compile(
                optimizer=opt,
                loss=weighted_MSE_loss_default,
                experimental_run_tf_function=False,
            )

        return model

    def create_x140_model(self):

        input = Input(shape=self.input_shape, name="input_1")
        conv1 = Conv2D(filters=self.M, kernel_size=3, padding="same", name="conv1")
        x = conv1(input)
        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_pre")(x)

        # first hidden layer has slightly different strcture
        hidden_0_1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_0_1")
        x = hidden_0_1(x)
        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_0")(x)

        if 0 in self.CP_layer_cfg:
            R = self.CP_layer_cfg[0]
            hidden_0_2 = Conv2D(filters=R, kernel_size=1, name="hidden_0_2")
        else:
            hidden_0_2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_0_2")
        x = hidden_0_2(x)

        if 0 in self.CP_layer_cfg:

            if tf.test.is_gpu_available():
                layer3b = Conv2D(
                    filters=R,
                    kernel_size=(3, 1),
                    groups=R,
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                layer3c = Conv2D(
                    filters=R,
                    kernel_size=(1, 3),
                    groups=R,
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
            else:
                layer3b = DepthwiseConv2D(
                    kernel_size=(3, 1),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                layer3c = DepthwiseConv2D(
                    kernel_size=(1, 3),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )

            x = layer3b(x)
            x = layer3c(x)

        elif 0 in self.DSC_layer_cfg:
            # Grouped convolution is not cupported currenlty on tesnorflow CPU
            # Separable convolutions are realized using Grouped convlution to make training faster,
            # as Separable convolution layers are sub optimally implemented in CUDA gpu
            if tf.test.is_gpu_available():
                layer3a = Conv2D(
                    filters=self.K,
                    kernel_size=(3, 3),
                    groups=self.K,
                    padding="same",
                    name="hidden_0" + "_3a",
                )
            else:
                layer3a = DepthwiseConv2D(
                    kernel_size=(3, 3), padding="same", name="hidden_0" + "_3a"
                )

            x = layer3a(x)

            layer3b = Conv2D(
                filters=self.K, kernel_size=1, padding="same", name="hidden_0" + "_3b"
            )
            x = layer3b(x)

        else:
            hidden_0_3 = Conv2D(
                filters=self.K, kernel_size=3, padding="same", name="hidden_0_3"
            )
            x = hidden_0_3(x)

        w_prev = None
        for idx in range(1, self.N):
            if idx in self.CP_layer_cfg:
                last_layer = False
                if idx == (self.N - 1):
                    last_layer = True
                x, w_prev = self.hidden_layer_CP(
                    idx, x, last_layer, wts=None, wts_prev=w_prev
                )
            elif idx in self.DSC_layer_cfg:
                x = self.hidden_layer_DSC(idx, x)
            else:
                x = self.hidden_layer(idx, x)

        output_layer = Conv2D(
            filters=self.num_output_channels,
            kernel_size=3,
            padding="same",
            name="output_layer",
        )
        x = output_layer(x)

        res_sliced = x[:, 4:68, 4:68, 0:6]
        input_sliced = input[:, 4:68, 4:68, 0:6]

        output = Add(name="add")([res_sliced, input_sliced])

        model = Model(inputs=input, outputs=output)

        if self.training:
            if self.lR:
                opt = keras.optimizers.Adam(learning_rate=self.lR)
            else:
                opt = keras.optimizers.Adam()
            model.compile(
                optimizer=opt,
                loss=weighted_MSE_loss_default,
                experimental_run_tf_function=False,
            )

        return model

    def get_model(self):
        if self.ref_model_file:
            if self.ref_model_type == "baseline":
                target_model = self.create_x140_model_from_ref()
                return target_model
            else:
                target_model = keras.models.load_model(
                    self.ref_model_file, compile=False
                )
                if self.training:
                    if self.lR:
                        opt = keras.optimizers.Adam(learning_rate=self.lR)
                    else:
                        opt = keras.optimizers.Adam()
                    target_model.compile(
                        optimizer=opt,
                        loss=weighted_MSE_loss_default,
                        experimental_run_tf_function=False,
                    )
                return target_model
        else:
            return self.create_x140_model()


class LC_NNLF_model:
    def __init__(self, model_params, training=False, training_params=None):

        # compile the model if training is True
        self.training = training

        self.K = model_params["K"]
        self.M_Y = model_params["M_Y"]
        self.K_Y = model_params["K_Y"]
        self.M_C = model_params["M_C"]

        # if self.K <= self.K_Y:
        #    raise modelParamsError("K should be greater than Ky")
        # self.K_C = self.K - self.K_Y

        self.K_C = model_params["K_C"]

        self.N_Y = model_params["N_Y"]
        self.N_C = model_params["N_C"]

        self.model_type = model_params["model_type"]
        self.M = model_params["M"]

        if self.model_type == "cp":
            self.R = model_params["R"]

        # input shape to network
        self.input_shape = (72, 72, 10)
        self.output_shape = (64, 64, 6)

        if training:
            if "learning_rate" in training_params:
                self.lR = training_params["learning_rate"]
            else:
                self.lR = None
        # Paramete for Relu activation layers in the network
        self.alpha = 0.2

        # Model file from which weights need to be initialized
        # Valid only for CP and baseline network
        if "ref_model" in model_params:
            self.ref_model_file = model_params["ref_model"]

            if "ref_model_type" in model_params:
                self.ref_model_type = model_params["ref_model_type"]
            else:
                raise modelParamsError(
                    "Ref model type must be mentioned, when ref model file is given"
                )
        else:
            self.ref_model_file = ""
            self.ref_model_type = ""

        self.CP_layer_cfg_y = {}
        self.CP_layer_cfg_c = {}

        self.DSC_layer_cfg_y = {}
        self.DSC_layer_cfg_c = {}

        if self.model_type == "cp":
            if "CP_layers_y" in model_params:
                self.CP_layer_cfg_y = model_params["CP_layers_y"]
                self.CP_layer_cfg_y = {
                    int(k): int(v) for k, v in self.CP_layer_cfg_y.items()
                }

            if "CP_layers_c" in model_params:
                self.CP_layer_cfg_c = model_params["CP_layers_c"]
                self.CP_layer_cfg_c = {
                    int(k): int(v) for k, v in self.CP_layer_cfg_c.items()
                }

        if self.model_type == "dsc":
            if "DSC_layers_y" in model_params:
                self.DSC_layer_cfg_y = model_params["DSC_layers_y"]

            if "DSC_layers_c" in model_params:
                self.DSC_layer_cfg_c = model_params["DSC_layers_c"]

    def hidden_layer(self, idx, input, is_luma, weights=None):

        if is_luma:
            M = self.M_Y
            K = self.K_Y
            layer_suffix = str(idx) + "_y"
        else:
            M = self.M_C
            K = self.K_C
            layer_suffix = str(idx) + "_c"

        layer1 = Conv2D(filters=M, kernel_size=1, name="hidden_" + layer_suffix + "_1")
        x = layer1(input)

        if weights is not None:
            layer1.set_weights(weights[0])

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + layer_suffix)(x)
        layer2 = Conv2D(filters=K, kernel_size=1, name="hidden_" + layer_suffix + "_2")
        x = layer2(x)

        if weights is not None:
            layer2.set_weights(weights[1])

        layer3 = Conv2D(
            filters=K,
            kernel_size=3,
            padding="same",
            name="hidden_" + layer_suffix + "_3",
        )
        out = layer3(x)

        if weights is not None:
            layer3.set_weights(weights[2])

        return out

    def hidden_layer_CP(self, idx, input, is_luma, last_layer, wts=None, wts_prev=None):

        wts_for_next = None

        if is_luma:
            M = self.M_Y
            K = self.K_Y
            layer_suffix = str(idx) + "_y"
            R = self.CP_layer_cfg_y[idx]
        else:
            M = self.M_C
            K = self.K_C
            layer_suffix = str(idx) + "_c"
            R = self.CP_layer_cfg_c[idx]

        layer1 = Conv2D(filters=M, kernel_size=1, name="hidden_" + layer_suffix + "_1")
        x = layer1(input)

        if wts is not None:
            if wts_prev is None:
                layer1.set_weights(wts[0])
            else:
                b_prev = wts_prev[1].reshape(-1, 1)
                prev_wt_matrix = np.moveaxis(wts_prev[0][0, 0, :, :], 0, 1)
                cur_wt_matrix = np.moveaxis(wts[0][0][0, 0, :, :], 0, 1)
                b_cur = wts[0][1].reshape(-1, 1)

                wts_prod = np.matmul(cur_wt_matrix, prev_wt_matrix)
                bias_fused = np.add(np.matmul(cur_wt_matrix, b_prev), b_cur)

                wt_matrix = np.moveaxis(wts_prod, 0, 1)
                layer1.set_weights(
                    [wt_matrix[np.newaxis, np.newaxis, :, :], bias_fused.flatten()]
                )

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + layer_suffix)(x)
        layer2 = Conv2D(filters=R, kernel_size=1, name="hidden_" + layer_suffix + "_2")
        x = layer2(x)

        if wts is not None:
            cp_factors = parafac(
                np.moveaxis(wts[2][0], 2, 0), R, n_iter_max=10000, linesearch=True
            )

            cur_wt_matrix = np.moveaxis(cp_factors[1][0], 0, 1)
            prev_wt_matrix = np.moveaxis(wts[1][0][0, 0, :, :], 0, 1)

            b_prev = wts[1][1].reshape(-1, 1)
            b_cur = np.matmul(cur_wt_matrix, b_prev)

            wts_prod = np.matmul(cur_wt_matrix, prev_wt_matrix)
            wt_matrix = np.moveaxis(wts_prod, 0, 1)
            layer2.set_weights(
                [wt_matrix[np.newaxis, np.newaxis, :, :], b_cur.flatten()]
            )

        # Grouped convolution is not cupported currenlty on tesnorflow CPU
        # Separable convolutions are realized using Grouped convlution to make training faster,
        # as Separable convolution layers are sub optimally implemented in CUDA gpu
        #
        if tf.test.is_gpu_available():
            layer3b = Conv2D(
                filters=R,
                kernel_size=(3, 1),
                use_bias=False,
                groups=R,
                padding="same",
                name="hidden_" + layer_suffix + "_3b",
            )
            x = layer3b(x)

            layer3c = Conv2D(
                filters=R,
                kernel_size=(1, 3),
                use_bias=False,
                groups=R,
                padding="same",
                name="hidden_" + layer_suffix + "_3c",
            )
            x = layer3c(x)

            if wts is not None:
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, np.newaxis, :]])
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, np.newaxis, :]])

        else:
            layer3b = DepthwiseConv2D(
                kernel_size=(3, 1),
                use_bias=False,
                padding="same",
                name="hidden_" + layer_suffix + "_3b",
            )
            x = layer3b(x)

            layer3c = DepthwiseConv2D(
                kernel_size=(1, 3),
                use_bias=False,
                padding="same",
                name="hidden_" + layer_suffix + "_3c",
            )
            x = layer3c(x)

            if wts is not None:
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, :, np.newaxis]])
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, :, np.newaxis]])

        if last_layer:
            layer3d = Conv2D(
                filters=K, kernel_size=1, name="hidden_" + layer_suffix + "_3d"
            )
            x = layer3d(x)

            if wts is not None:
                layer3d.set_weights(
                    [
                        np.moveaxis(cp_factors[1][3], 0, 1)[
                            np.newaxis, np.newaxis, :, :
                        ],
                        wts[2][1],
                    ]
                )

        else:
            if wts is not None:
                wts_for_next = [
                    np.moveaxis(cp_factors[1][3], 0, 1)[np.newaxis, np.newaxis, :, :],
                    wts[2][1],
                ]

        return x, wts_for_next

    def hidden_layer_DSC(self, idx, input, weights=None):

        layer1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_" + str(idx) + "_1")
        x = layer1(input)
        if weights is not None:
            layer1.set_weights(weights[0])

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_" + str(idx))(x)
        layer2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_" + str(idx) + "_2")
        x = layer2(x)

        if weights is not None:
            layer2.set_weights(weights[1])

        if tf.test.is_gpu_available():
            layer3_a = Conv2D(
                filters=self.K,
                kernel_size=(3, 3),
                groups=self.K,
                padding="same",
                name="hidden_" + str(idx) + "_3a",
            )
        else:
            layer3_a = DepthwiseConv2D(
                kernel_size=(3, 3), padding="same", name="hidden_" + str(idx) + "_3a"
            )

        x = layer3_a(x)

        layer3_b = Conv2D(
            filters=self.K,
            kernel_size=1,
            padding="same",
            name="hidden_" + str(idx) + "_3b",
        )
        out = layer3_b(x)

        return out

    def create_LC_NNLF_model(self):

        input = Input(shape=self.input_shape, name="input_1")

        conv1 = Conv2D(filters=self.M, kernel_size=3, padding="same", name="conv1")
        x = conv1(input)
        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_pre")(x)

        # first hidden layer has slightly different strcture
        hidden_0_1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_0_1")
        x = hidden_0_1(x)

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_0")(x)

        if self.model_type == "cp":
            hidden_0_2 = Conv2D(filters=self.R, kernel_size=1, name="hidden_0_2")
        elif self.model_type == "baseline":
            hidden_0_2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_0_2")

        x = hidden_0_2(x)

        if self.model_type == "cp":
            if tf.test.is_gpu_available():
                layer3b = Conv2D(
                    filters=self.R,
                    kernel_size=(3, 1),
                    groups=self.R,
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)

                layer3c = Conv2D(
                    filters=self.R,
                    kernel_size=(1, 3),
                    groups=self.R,
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)

            else:
                layer3b = DepthwiseConv2D(
                    kernel_size=(3, 1),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)

                layer3c = DepthwiseConv2D(
                    kernel_size=(1, 3),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)

            layer3d = Conv2D(filters=self.K, kernel_size=1, name="hidden_0" + "_3d")
            x = layer3d(x)

        elif self.model_type == "dsc":
            # Grouped convolution is not cupported currenlty on tesnorflow CPU
            # Separable convolutions are realized using Grouped convlution to make training faster,
            # as Separable convolution layers are sub optimally implemented in CUDA gpu
            if tf.test.is_gpu_available():
                layer3a = Conv2D(
                    filters=self.K,
                    kernel_size=(3, 3),
                    groups=self.K,
                    padding="same",
                    name="hidden_0" + "_3a",
                )
            else:
                layer3a = DepthwiseConv2D(
                    kernel_size=(3, 3), padding="same", name="hidden_0" + "_3a"
                )

            x = layer3a(x)

            layer3b = Conv2D(
                filters=self.K, kernel_size=1, padding="same", name="hidden_0" + "_3b"
            )
            x = layer3b(x)

        else:
            hidden_0_3 = Conv2D(
                filters=self.K, kernel_size=3, padding="same", name="hidden_0_3"
            )
            x = hidden_0_3(x)

        x_Y = x[:, :, :, :16]
        x_C = x[:, :, :, 16:]

        w_Y = None
        for idx in range(1, self.N_Y):
            if idx in self.CP_layer_cfg_y:
                last_layer = False
                if idx == (self.N_Y - 1):
                    last_layer = True
                x_Y, w_Y = self.hidden_layer_CP(
                    idx, x_Y, True, last_layer, wts=None, wts_prev=w_Y
                )
            elif idx in self.DSC_layer_cfg_y:
                x_Y = self.hidden_layer_DSC(idx, x_Y, True)
            else:
                x_Y = self.hidden_layer(idx, x_Y, True)

        w_C = None
        for idx in range(1, self.N_C):
            if idx in self.CP_layer_cfg_c:
                last_layer = False
                if idx == (self.N_C - 1):
                    last_layer = True
                x_C, w_C = self.hidden_layer_CP(
                    idx, x_C, False, last_layer, wts=None, wts_prev=w_C
                )
            elif idx in self.DSC_layer_cfg_y:
                x_C = self.hidden_layer_DSC(idx, x_C, False)
            else:
                x_C = self.hidden_layer(idx, x_C, False)

        output_layer_Y = Conv2D(
            filters=4, kernel_size=3, padding="same", name="output_layer_Y"
        )
        x_Y = output_layer_Y(x_Y)

        output_layer_C = Conv2D(
            filters=2, kernel_size=3, padding="same", name="output_layer_C"
        )
        x_C = output_layer_C(x_C)

        res_sliced_y = x_Y[:, 4:68, 4:68, 0:4]
        input_sliced_y = input[:, 4:68, 4:68, 0:4]

        res_sliced_c = x_C[:, 4:68, 4:68, 0:2]
        input_sliced_c = input[:, 4:68, 4:68, 4:6]

        output_Y = Add(name="add_1")([res_sliced_y, input_sliced_y])
        output_C = Add(name="add_2")([res_sliced_c, input_sliced_c])

        output = tf.keras.layers.Concatenate()([output_Y, output_C])

        model = Model(inputs=input, outputs=output)

        if self.training:
            if self.lR:
                opt = keras.optimizers.Adam(learning_rate=self.lR)
            else:
                opt = keras.optimizers.Adam()
            model.compile(
                optimizer=opt,
                loss=weighted_MSE_loss_default,
                experimental_run_tf_function=False,
            )

        return model

    def create_LC_NNLF_model_from_ref(self):

        ref_model = keras.models.load_model(self.ref_model_file, compile=False)
        ref_model_wts_common = []
        ref_model_wts_luma = []
        ref_model_wts_chroma = []

        for layer in ref_model.layers:
            if len(layer.get_weights()) > 0:
                if ("_y_" in layer.name) or layer.name.endswith("_Y"):
                    ref_model_wts_luma.append(layer.get_weights())
                elif ("_c_" in layer.name) or layer.name.endswith("_C"):
                    ref_model_wts_chroma.append(layer.get_weights())
                else:
                    ref_model_wts_common.append(layer.get_weights())

        last_wt_idx = 0
        last_wt_idx_y = 0
        last_wt_idx_c = 0

        input = Input(shape=self.input_shape, name="input_1")

        conv1 = Conv2D(filters=self.M, kernel_size=3, padding="same", name="conv1")
        x = conv1(input)

        conv1.set_weights(ref_model_wts_common[last_wt_idx])
        last_wt_idx = last_wt_idx + 1

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_pre")(x)

        # first hidden layer has slightly different strcture
        hidden_0_1 = Conv2D(filters=self.M, kernel_size=1, name="hidden_0_1")
        x = hidden_0_1(x)

        hidden_0_1.set_weights(ref_model_wts_common[last_wt_idx])
        last_wt_idx = last_wt_idx + 1

        x = LeakyReLU(alpha=self.alpha, name="hidden_activation_0")(x)

        if self.model_type == "baseline":
            hidden_0_2 = Conv2D(filters=self.K, kernel_size=1, name="hidden_0_2")
            x = hidden_0_2(x)

            hidden_0_2.set_weights(ref_model_wts_common[last_wt_idx])
            last_wt_idx = last_wt_idx + 1

        elif self.model_type == "cp":
            hidden_0_2 = Conv2D(filters=self.R, kernel_size=1, name="hidden_0_2")
            x = hidden_0_2(x)

            wts_prev = np.moveaxis(
                ref_model_wts_common[last_wt_idx][0][0, 0, :, :], 0, 1
            )
            bias_prev = ref_model_wts_common[last_wt_idx][1]
            last_wt_idx = last_wt_idx + 1

            cp_factors = parafac(
                np.moveaxis(ref_model_wts_common[last_wt_idx][0], 2, 0),
                rank=self.R,
                n_iter_max=10000,
                linesearch=True,
            )

            cur_wt_matrix = np.moveaxis(cp_factors[1][0], 0, 1)

            wts_cur = np.moveaxis(np.matmul(cur_wt_matrix, wts_prev), 0, 1)[
                np.newaxis, np.newaxis, :, :
            ]
            bias_cur = np.matmul(cur_wt_matrix, bias_prev.reshape(-1, 1)).flatten()

            hidden_0_2.set_weights([wts_cur, bias_cur])

            #
            if tf.test.is_gpu_available():
                layer3b = Conv2D(
                    filters=self.R,
                    kernel_size=(3, 1),
                    use_bias=False,
                    groups=self.R,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, np.newaxis, :]])

                layer3c = Conv2D(
                    filters=self.R,
                    kernel_size=(1, 3),
                    use_bias=False,
                    groups=self.R,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, np.newaxis, :]])

            else:
                layer3b = DepthwiseConv2D(
                    kernel_size=(3, 1),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3b",
                )
                x = layer3b(x)
                layer3b.set_weights([cp_factors[1][1][:, np.newaxis, :, np.newaxis]])

                layer3c = DepthwiseConv2D(
                    kernel_size=(1, 3),
                    use_bias=False,
                    padding="same",
                    name="hidden_0" + "_3c",
                )
                x = layer3c(x)
                layer3c.set_weights([cp_factors[1][2][np.newaxis, :, :, np.newaxis]])

            layer3d = Conv2D(filters=self.K, kernel_size=1, name="hidden_0" + "_3d")
            x = layer3d(x)
            layer3d.set_weights(
                [
                    np.moveaxis(cp_factors[1][3], 0, 1)[np.newaxis, np.newaxis, :, :],
                    ref_model_wts_common[last_wt_idx][1],
                ]
            )

        elif 0 in self.DSC_layer_cfg:

            if tf.test.is_gpu_available():
                layer3a = Conv2D(
                    filters=self.K,
                    kernel_size=(3, 3),
                    groups=self.K,
                    padding="same",
                    name="hidden_0" + "_3a",
                )
            else:
                layer3a = DepthwiseConv2D(
                    kernel_size=(3, 3), padding="same", name="hidden_0" + "_3a"
                )

            x = layer3a(x)

            layer3b = Conv2D(
                filters=self.K, kernel_size=1, padding="same", name="hidden_0" + "_3b"
            )
            x = layer3b(x)

        else:

            hidden_0_3 = Conv2D(
                filters=self.K, kernel_size=3, padding="same", name="hidden_0_3"
            )
            x = hidden_0_3(x)
            hidden_0_3.set_weights(
                ref_model.get_layer(ref_model_wts_common[last_wt_idx]).get_weights()
            )

        last_wt_idx = last_wt_idx + 1

        x_Y = x[:, :, :, :16]
        x_C = x[:, :, :, 16:]

        w_Y = None
        w_C = None
        for idx in range(1, self.N_Y):
            if idx in self.CP_layer_cfg_y:
                last_layer = False
                if idx == (self.N_Y - 1):
                    last_layer = True

                wts = []
                wts.append(ref_model_wts_luma[last_wt_idx_y])
                wts.append(ref_model_wts_luma[last_wt_idx_y + 1])
                wts.append(ref_model_wts_luma[last_wt_idx_y + 2])

                x_Y, w_Y = self.hidden_layer_CP(
                    idx, x_Y, True, last_layer, wts=wts, wts_prev=w_Y
                )

            elif idx in self.DSC_layer_cfg_y:
                x_Y = self.hidden_layer_DSC(idx, x_Y, True)
            else:
                x_Y = self.hidden_layer(idx, x_Y, True)

            last_wt_idx_y = last_wt_idx_y + 3

        for idx in range(1, self.N_C):
            if idx in self.CP_layer_cfg_c:
                last_layer = False
                if idx == (self.N_C - 1):
                    last_layer = True

                wts = []
                wts.append(ref_model_wts_chroma[last_wt_idx_c])
                wts.append(ref_model_wts_chroma[last_wt_idx_c + 1])
                wts.append(ref_model_wts_chroma[last_wt_idx_c + 2])

                x_C, w_C = self.hidden_layer_CP(
                    idx, x_C, False, last_layer, wts=wts, wts_prev=w_C
                )

            elif idx in self.DSC_layer_cfg_y:
                x_C = self.hidden_layer_DSC(idx, x_C, False)
            else:
                x_C = self.hidden_layer(idx, x_C, False)

            last_wt_idx_c = last_wt_idx_c + 3

        output_layer_Y = Conv2D(
            filters=4, kernel_size=3, padding="same", name="output_layer_Y"
        )
        x_Y = output_layer_Y(x_Y)
        output_layer_Y.set_weights(ref_model_wts_luma[last_wt_idx_y])
        last_wt_idx_y = last_wt_idx_y + 1

        output_layer_C = Conv2D(
            filters=2, kernel_size=3, padding="same", name="output_layer_C"
        )
        x_C = output_layer_C(x_C)
        output_layer_C.set_weights(ref_model_wts_chroma[last_wt_idx_c])
        last_wt_idx_c = last_wt_idx_c + 1

        res_sliced_y = x_Y[:, 4:68, 4:68, 0:4]
        input_sliced_y = input[:, 4:68, 4:68, 0:4]

        res_sliced_c = x_C[:, 4:68, 4:68, 0:2]
        input_sliced_c = input[:, 4:68, 4:68, 4:6]

        output_Y = Add(name="add_1")([res_sliced_y, input_sliced_y])
        output_C = Add(name="add_2")([res_sliced_c, input_sliced_c])

        output = tf.keras.layers.Concatenate()([output_Y, output_C])

        model = Model(inputs=input, outputs=output)

        if self.training:
            if self.lR:
                opt = keras.optimizers.Adam(learning_rate=self.lR)
            else:
                opt = keras.optimizers.Adam()

            model.compile(
                optimizer=opt,
                loss=weighted_MSE_loss_default,
                experimental_run_tf_function=False,
            )

        return model

    def get_model(self):

        if self.ref_model_file:
            if self.model_type == self.ref_model_type:
                target_model = keras.models.load_model(
                    self.ref_model_file, compile=False
                )
                if self.training:
                    if self.lR:
                        opt = keras.optimizers.Adam(learning_rate=self.lR)
                    else:
                        opt = keras.optimizers.Adam()
                    target_model.compile(
                        optimizer=opt,
                        loss=weighted_MSE_loss_default,
                        experimental_run_tf_function=False,
                    )
                return target_model
            else:
                return self.create_LC_NNLF_model_from_ref()
        else:
            return self.create_LC_NNLF_model()
