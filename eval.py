import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('MIOPEN_USER_DB_PATH', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_CUSTOM_CACHE_DIR', os.path.join(_ROOT, '.miopen_db'))
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
os.environ.setdefault('TORCH_HOME', os.path.join(_ROOT, '.torch_cache'))
# 用户 Temp 里的 OneDrive 重解析点会让 HIP 在 amdhip64_7.dll 内原生崩溃。
_TEMP_DIR = os.path.join(_ROOT, '.tmp_hip')
os.makedirs(_TEMP_DIR, exist_ok=True)
os.environ['TEMP'] = _TEMP_DIR
os.environ['TMP'] = _TEMP_DIR
import time
import argparse
from thop import profile
from net.net import net
from data import get_eval_set
from torchvision import transforms
from torch.utils.data import DataLoader
from utils import *


parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--testBatchSize', type=int, default=1, help='testing batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
# parser.add_argument('--data_test', type=str, default='.dataset/PairLIE-testing-dataset/LOL-test/raw')
parser.add_argument('--data_test', type=str, default='.dataset/PairLIE-testing-dataset/LOL-test/raw')
# parser.add_argument('--data_test', type=str, default='.dataset/PairLIE-testing-dataset/SICE-test/image')
# parser.add_argument('--data_test', type=str, default='.dataset/PairLIE-testing-dataset/MEF')
parser.add_argument('--model', default='weights/PairLIE.pth', help='Pretrained base model')  
parser.add_argument('--output_folder', type=str, default='results/LOL/')
parser.add_argument('--gamma', type=float, default=0.14,
                    help='illumination exponent: default 0.2, LOL 0.14')
parser.add_argument('--no_pnet', action='store_true',
                    help='skip the projection branch (i = I) at inference; '
                         'use for the no_pnet ablation checkpoint')
opt = parser.parse_args()


print('===> Loading datasets')
test_set = get_eval_set(opt.data_test)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

print('===> Building model')
model = net().cuda()
model.load_state_dict(torch.load(opt.model, map_location=lambda storage, loc: storage))
print('Pre-trained model is loaded.')

def eval():
    torch.set_grad_enabled(False)
    model.eval()
    print('\nEvaluation:')
    for batch in testing_data_loader:
        with torch.no_grad():
            input, name = batch[0], batch[1]
        input = input.cuda()
        print(name)

        with torch.no_grad():
            if opt.no_pnet:
                # no_pnet 消融：P-Net 未参与训练，必须绕过它，直接用 L/R 网
                L = model.L_net(input)
                R = model.R_net(input)
                X = input
            else:
                L, R, X = model(input)
            D = input- X        
            I = torch.pow(L, opt.gamma) * R  # default=0.2, LOL=0.14.
            # flops, params = profile(model, (input,))
            # print('flops: ', flops, 'params: ', params)

        for sub in ('L', 'R', 'I', 'D'):
            os.makedirs(os.path.join(opt.output_folder, sub), exist_ok=True)

        L = L.cpu()
        R = R.cpu()
        I = I.cpu()
        D = D.cpu()        

        L_img = transforms.ToPILImage()(L.squeeze(0))
        R_img = transforms.ToPILImage()(R.squeeze(0))
        I_img = transforms.ToPILImage()(I.squeeze(0))                
        D_img = transforms.ToPILImage()(D.squeeze(0))  

        L_img.save(opt.output_folder + '/L/' + name[0])
        R_img.save(opt.output_folder + '/R/' + name[0])
        I_img.save(opt.output_folder + '/I/' + name[0])  
        D_img.save(opt.output_folder + '/D/' + name[0])                       

    torch.set_grad_enabled(True)

eval()
