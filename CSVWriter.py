from datetime import datetime
import MoveNetV2

for i in range(1, 15):
    print(datetime.now().strftime("%H:%M:%S"))
    MoveNetV2.process_images(f'NB{i}.MOV')
