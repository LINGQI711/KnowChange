
class DataConfig:
    data_name = ""
    root_dir = ""
    label_transform = ""
    def get_data_config(self, data_name):
        self.data_name = data_name
        if data_name == 'LEVIR':
            self.label_transform = "norm"
            self.root_dir = '/home/user/datasets/LEVIR-CD+/LEVIR-CD+/test_512'
        elif data_name == 'LEVIR-Sample':
            self.label_transform = "norm"
            self.root_dir = '/home/user/datasets/LEVIR-CD+/LEVIR-CD+/test_512_sampled_5'
        elif data_name == 'DSIFN':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/DSIFN-CD'
        elif data_name == 'DSIFN-Sample':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/DSIFN-CD-Sampled-5'
        elif data_name == 'WHU-GCD':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/WHU-GCD-ChangeFormer2/WHU-GCD-ChangeFormer'
        elif data_name == 'WHU-CD':
            self.label_transform = "norm"
            self.root_dir = '/home/user/datasets/WHU-CD/WHUCD-Changeformer'
        elif data_name == 'WHU':
            self.label_transform = "norm"
            self.root_dir = '/home/user/datasets/WHU-CD/WHU-CD/test'
        elif data_name == 'WHU-CD-Sample':
            self.label_transform = "norm"
            self.root_dir = '/home/user/datasets/WHU-CD/WHUCD-Changeformer_sampled_5'
        elif data_name == 'CDD':
            self.label_transform = "norm"
            self.root_dir = '/media/lidan/ssd2/CDData/CDD-CD-256/'
        elif data_name == 'TYPO':
            self.label_transform = "norm"
            self.root_dir = '/media/lidan/ssd2/CDData/TYPO/'
        elif data_name == 'quick_start_LEVIR':
            self.root_dir = './samples_LEVIR/'
        elif data_name == 'quick_start_DSIFN':
            self.root_dir = './samples_DSIFN/'
        elif data_name == 'Random':
            self.label_transform = "norm"
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Random"
        elif data_name == 'Copy-Paste':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Copy-Paste'
        elif data_name == 'Flux':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux'
        elif data_name == 'LEVIR-CD-GEN':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/LEVIR-CD-Gen'
        elif data_name == 'Random_Style':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Random_Style'
        elif data_name == 'Flux_Style':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux-Style'
        elif data_name == 'Copy-Paste-Style-Semantic':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/copy-paste-discrete'
        elif data_name == 'Flux_Style_More':
            self.label_transform = "norm"
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux-Style-More'
        elif data_name == 'Random_Style_limited':
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Random_Style_limited"
        elif data_name == "SynthWorld":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SynthWorld"
        elif data_name == "Copy-Paste_Style_Category":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Copy-Paste_Style_Category"
        elif data_name == "Random_Style_Category":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Random_Style_Category"
        elif data_name == "Flux_Style_1_3":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_Style_1_3"
        elif data_name == "Flux_Category_1_3":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_Category_1_3"
        elif data_name == "FSC-180K":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC-180K"
        elif data_name == "FSC-180K_sample":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC-180K_sample"
        elif data_name == "Flux_VLM":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM"
        elif data_name == "Flux_VLM_V2":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V2"
        elif data_name == "Flux_VLM_V3":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V3"
        elif data_name == "Flux_VLM_V4":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4"
        elif data_name == "BANDON":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/datasets/BANDON/BANDON-Changeformer"
        elif data_name == "Flux_random":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_random"
        elif data_name=="Changen2":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/datasets/Changen-S9-27K"
        elif data_name=="Changen-S1":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/datasets/Changen2-S1-15k/Processed_CD"
        elif data_name=="Flux_VLM_V4_sample_1percent":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_sampled_1percent"
        elif data_name=="Flux_VLM_V4_sample_5percent":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_sampled_5percent"
        elif data_name=="Flux_VLM_V4_sample_25percent":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_sampled_25percent"
        elif data_name=="Flux_VLM_V4_sample_50percent":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_sampled_50percent"
        elif data_name=="Flux_VLM_V4_sample_75percent":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_VLM_V4_sampled_75percent"
        elif data_name=="SECOND":
            self.label_transform = 'norm'
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SECOND'
        elif data_name=="SECOND-Sample":
            self.label_transform = 'norm'
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SECOND-Sampled-5'
        elif data_name=="SCD_V15_50":
            self.label_transform = 'norm'
            self.root_dir = '/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SCD_V15_50'
        elif data_name == "data_Gen_FSC_BCD":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/data_Gen_FSC_BCD"
        elif data_name == "Flux_LEVIR_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_LEVIR_Sampled_5"
        elif data_name == "Changen2_LEVIR_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Changen2_LEVIR_Sampled_5"
        elif data_name == "Flux_WHU_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_WHU_Sampled_5"
        elif data_name == "Changen2_WHU_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Changen2_WHU_Sampled_5"
        elif data_name == "Flux_SECOND_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_SECOND_Sampled_5"
        elif data_name == "Changen2_SECOND_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Changen2_SECOND_Sampled_5"
        elif data_name == "Flux_DSIFN_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Flux_DSIFN_Sampled_5"
        elif data_name == "Changen2_DSIFN_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/Changen2_DSIFN_Sampled_5"
        elif data_name == "SynthWorld_LEVIR_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SynthWorld_LEVIR_Sampled_5"
        elif data_name == "SynthWorld_WHU_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SynthWorld_WHU_Sampled_5"
        elif data_name == "FSC_LEVIR_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC_LEVIR_Sampled_5"
        elif data_name == "FSC_WHU_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC_WHU_Sampled_5"
        elif data_name == "FSC_DSIFN_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC_DSIFN_Sampled_5"
        elif data_name == "SynthWorld_SECOND_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SynthWorld_SECOND_Sampled_5"
        elif data_name == "SynthWorld_DSIFN_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/SynthWorld_DSIFN_Sampled_5"
        elif data_name == "FSC_SECOND_Sampled_5":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/FSC_SECOND_Sampled_5"
        elif data_name == "data_Gen_Changen2_BCD":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/data_Gen_Changen2_BCD"
        elif data_name == "data_Gen_Changen2_BCD_ours":
            self.label_transform = 'norm'
            self.root_dir = "/home/user/KnowChange/Lab/Lab1/Changeformer/ChangeFormer-main/data/data_Gen_Changen2_BCD_ours"
        else:
            raise TypeError('%s has not defined' % data_name)
        return self


if __name__ == '__main__':
    data = DataConfig().get_data_config(data_name='LEVIR')
    print(data.data_name)
    print(data.root_dir)
    print(data.label_transform)

