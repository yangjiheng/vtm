SequenceTable = [
  ['A_S01', 'Bamboo_3840x2160_25fps_10bit_420.yuv',                     3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S02', 'BlackBird_3840x2160_25fps_10bit_420.yuv',                  3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S03', 'BoyDressing1_3840x2160_50fps_10bit_420.yuv',               3840, 2160, 0,  65,  50,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S04', 'BoyDressing2_3840x2160_50fps_10bit_420.yuv',               3840, 2160, 0,  65,  50,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S05', 'BoyMakingUp1_3840x2160_50fps_10bit_420.yuv',               3840, 2160, 0,  65,  50,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S06', 'BoyMakingUp2_3840x2160_50fps_10bit_420.yuv',               3840, 2160, 0,  65,  50,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S07', 'BoyWithCostume_3840x2160_50fps_10bit_420.yuv',             3840, 2160, 0,  65,  50,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S08', 'BuildingTouristAttraction1_3840x2160_25fps_10bit_420.yuv', 3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S09', 'BuildingTouristAttraction2_3840x2160_25fps_10bit_420.yuv', 3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S10', 'BuildingTouristAttraction3_3840x2160_25fps_10bit_420.yuv', 3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S11', 'CableCar_3840x2160_25fps_10bit_420.yuv',                   3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S12', 'ChefCooking1_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S13', 'ChefCooking2_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S14', 'ChefCooking3_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S15', 'ChefCooking4_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S16', 'ChefCooking5_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S17', 'ChefCuttingUp1_3840x2160_25fps_10bit_420.yuv',             3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S18', 'ChefCuttingUp2_3840x2160_25fps_10bit_420.yuv',             3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S19', 'DryRedPepper_3840x2160_25fps_10bit_420.yuv',               3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
  ['A_S20', 'FilmMachine_3840x2160_25fps_10bit_420.yuv',                3840, 2160, 0,  65,  25,  10, '22 27 32 37 42', 'R22 R27 R32 R37 R42',  4.1],
]


TemporalSubsampleRatio = 1

for seq_data in SequenceTable:
    seq_key, seq_file_name, width, height, StartFrame, FramesToBeEncoded, FrameRate, InputBitDepth, QPs, RateNames, level = seq_data
    
    QPs = QPs.split(' ')
    RateNames = RateNames.split(' ')
    QPs_RateNames = []
    for QP, RateName in zip(QPs,RateNames):
        commonFileName = ('T2RA_' + seq_key + '_' + RateName + '_qp' + QP + '_s' + str(StartFrame) 
        + '_f' + str(FramesToBeEncoded) + '_t' + str(TemporalSubsampleRatio)) 
        binFile = 'Bin_' + commonFileName + '.bin'
        print(binFile)
