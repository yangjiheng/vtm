import sys
import os
import json
import shutil
import tensorflow as tf
from tensorflow import keras
import tensorflow.python.util.deprecation as deprecation
from NNLF_models import X0140_model, LC_NNLF_model, InpVal_model
from NNLF_data_loader import X0140_data_loader
import keras.backend as K
from NNLF_models import weighted_MSE_1211, weighted_MSE_411


def ra_lr_scheduler_st1(epoch, lr):
    if epoch == 20:
        return lr * 0.5
    elif epoch == 30:
        return lr * 0.2
    elif epoch == 35:
        return lr * 0.1
    else:
        return lr


def ra_lr_scheduler_st2(epoch, lr):
    if epoch == 10:
        return lr * 0.5
    elif epoch == 20:
        return lr * 0.2
    elif epoch == 25:
        return lr * 0.1
    else:
        return lr


def ai_lr_scheduler(epoch, lr):
    if (epoch >= 300) and (epoch % 50 == 0):
        return lr * 0.1
    else:
        return lr


def train_NNLF():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    deprecation._PRINT_DEPRECATION_WARNINGS = False

    cfg = json.load(open(sys.argv[1]))

    model_params = cfg["model_parameters"]
    training_data_info = cfg["training_data"]
    training_params = cfg["training_parameters"]
    out_artifacts = cfg["out_artifacts"]

    if not os.path.exists(out_artifacts["out_dir"]):
        os.makedirs(out_artifacts["out_dir"])

    train_dir_list = training_data_info["train_dir_list"]
    valid_dir_list = training_data_info["valid_dir_list"]
    gt_train_dir_list = training_data_info["gt_train_dir_list"]
    gt_valid_dir_list = training_data_info["gt_valid_dir_list"]

    chkpt_dir = os.path.join(out_artifacts["out_dir"], "checkpoints")
    tensorboard_logs = os.path.join(out_artifacts["out_dir"], "tensorboardlogs")
    best_checkpoint_filepath = os.path.join(out_artifacts["out_dir"], "model")

    train_data_file_list = []
    train_data_gt_file_list = []

    qp_list = model_params["qp_list"]

    gt_prefix = ""
    if training_params["encode_cfg"] == "AI":
        gt_prefix = "DIV2K"

    for train_dir in train_dir_list:
        for train_file in os.listdir(train_dir):
            train_basename = os.path.splitext(train_file)[0]
            train_base_split = train_basename.split("_")

            if int(train_base_split[2]) not in qp_list:
                continue

            gt_file = (
                gt_prefix
                + "_".join(train_base_split[:2] + train_base_split[4:])
                + ".yuv"
            )
            for gt_train_dir in gt_train_dir_list:
                gt_file_full_path = os.path.join(gt_train_dir, gt_file)
                if os.path.exists(gt_file_full_path):
                    train_data_gt_file_list.append(gt_file_full_path)
                    break
            train_data_file_list.append(os.path.join(train_dir, train_file))

    if len(train_data_file_list) != len(train_data_gt_file_list):
        print("Train data and ground truth data are not of same size")
        return

    test_data_file_list = []
    test_data_gt_file_list = []

    for valid_dir in valid_dir_list:
        for valid_file in os.listdir(valid_dir):
            valid_basename = os.path.splitext(valid_file)[0]
            valid_base_split = valid_basename.split("_")
            if int(valid_base_split[2]) not in qp_list:
                continue
            gt_file = (
                gt_prefix
                + "_".join(valid_base_split[:2] + valid_base_split[4:])
                + ".yuv"
            )

            for gt_valid_dir in gt_valid_dir_list:
                gt_file_full_path = os.path.join(gt_valid_dir, gt_file)
                if os.path.exists(gt_file_full_path):
                    test_data_gt_file_list.append(gt_file_full_path)
                    break
            test_data_file_list.append(os.path.join(valid_dir, valid_file))

    if len(test_data_file_list) != len(test_data_gt_file_list):
        print("Test data and ground truth data are not of same size")
        return

    graph = tf.Graph()
    with graph.as_default():
        # Prepare dataset
        training_generator = X0140_data_loader(
            train_data_file_list,
            train_data_gt_file_list,
            batch_size=training_params["batch_size"],
            is_train_data=True,
            augment_data=training_params["augment_data"],
        )
        validation_generator = X0140_data_loader(
            test_data_file_list,
            test_data_gt_file_list,
            batch_size=training_params["batch_size"],
            is_train_data=False,
            augment_data=training_params["augment_data"],
        )

        checkpoint_filepattern = "weights-{epoch:03d}-{val_loss:.8f}.ckpt"
        checkpoint_filepath = os.path.sep.join([chkpt_dir, checkpoint_filepattern])

        model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            monitor="val_loss",
            mode="min",
            save_weights_only=True,
        )
        tb_callback = tf.keras.callbacks.TensorBoard(
            log_dir=tensorboard_logs, write_graph=False, profile_batch=1
        )

        start_epoch = 0
        init_val_loss = None
        if model_params["model_arch"] == "X0140":
            model_obj = X0140_model(model_params, True, training_params)
            model = model_obj.get_model()
        elif model_params["model_arch"] == "LC_NNLF":
            model_obj = LC_NNLF_model(model_params, True, training_params)
            model = model_obj.get_model()
        else:
            model = None

        if model is None:
            print("Unable to create " + str(model_params["model_arch"]) + " model")
            return
        else:
            print(model.summary())

        if training_params["resume_chkpt"]:
            checkpoint_path = training_params["resume_chkpt"]
            model.load_weights(checkpoint_path).expect_partial()
            # resume from checkpoint sets LR from checkpoint
            if training_params["learning_rate"]:
                K.set_value(
                    model.optimizer.learning_rate, training_params["learning_rate"]
                )
            checkpoint_file_name = os.path.splitext(os.path.basename(checkpoint_path))[
                0
            ]
            start_epoch = int(checkpoint_file_name.split("-")[1])
            init_val_loss = float(checkpoint_file_name.split("-")[2])

        best_model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=best_checkpoint_filepath,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=init_val_loss,
        )

        lr_callback = tf.keras.callbacks.LearningRateScheduler(ai_lr_scheduler)
        if training_params["encode_cfg"] == "RA_stage1":
            lr_callback = tf.keras.callbacks.LearningRateScheduler(ra_lr_scheduler_st1)
        elif training_params["encode_cfg"] == "RA_stage2":
            lr_callback = tf.keras.callbacks.LearningRateScheduler(ra_lr_scheduler_st2)

        # Copy the config file to the output directory for reference
        shutil.copy(
            sys.argv[1],
            os.path.join(
                out_artifacts["out_dir"],
                "config_file_start_epoch_" + str(start_epoch) + ".json",
            ),
        )

        # Printing initial validation loss, just between input to NNLF and ground truth
        empty_model_obj = InpVal_model()
        empty_model = empty_model_obj.create_model()
        init_hist = empty_model.evaluate(
            validation_generator,
            workers=training_params["num_workers"],
            use_multiprocessing=True,
            verbose=1,
        )
        no_nnlf_loss_file = open(
            os.path.join(out_artifacts["out_dir"], "valLoss_without_NNLF.txt"), "w"
        )
        print("Validation directory list: ", valid_dir_list, file=no_nnlf_loss_file)
        print("The loss without NNLF is :", init_hist, file=no_nnlf_loss_file)
        no_nnlf_loss_file.close()

        if "train_iter" in cfg.keys():
            for i, train_iter in enumerate(cfg["train_iter"]):
                if start_epoch > train_iter["end_epoch"]:
                    continue
                opt = keras.optimizers.Adam(learning_rate=train_iter["learning_rate"])
                loss_function = None
                if train_iter["loss"] == "weighted_MSE_411":
                    loss_function = weighted_MSE_411
                elif train_iter["loss"] == "weighted_MSE_1211":
                    loss_function = weighted_MSE_1211
                else:
                    print("ERROR: The loss function passed in config file is invalid")
                    exit(-1)
                model.compile(
                    optimizer=opt,
                    loss=loss_function,
                    experimental_run_tf_function=False,
                )

                if (i > 0) and (
                    (cfg["train_iter"][i - 1]["loss"] == "weighted_MSE_411")
                    and (train_iter["loss"] == "weighted_MSE_1211")
                ):
                    init_val_loss = None
                    best_model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
                        filepath=best_checkpoint_filepath,
                        monitor="val_loss",
                        mode="min",
                        save_best_only=True,
                        initial_value_threshold=init_val_loss,
                    )

                model.fit(
                    training_generator,
                    validation_data=validation_generator,
                    use_multiprocessing=True,
                    workers=training_params["num_workers"],
                    initial_epoch=start_epoch,
                    epochs=train_iter["end_epoch"],
                    callbacks=[
                        model_checkpoint_callback,
                        best_model_checkpoint_callback,
                        tb_callback,
                        lr_callback,
                    ],
                )
                start_epoch = train_iter["end_epoch"]
        else:
            model.fit(
                training_generator,
                validation_data=validation_generator,
                use_multiprocessing=True,
                workers=training_params["num_workers"],
                initial_epoch=start_epoch,
                epochs=training_params["num_epochs"],
                callbacks=[
                    model_checkpoint_callback,
                    best_model_checkpoint_callback,
                    tb_callback,
                    lr_callback,
                ],
            )


def gpu_mem_growth():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            # Currently, memory growth needs to be the same across GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices("GPU")
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(e)
    return


if __name__ == "__main__":
    gpu_mem_growth()
    train_NNLF()
