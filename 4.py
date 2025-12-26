import torch
from model import Model
import config as c

def count_model_parameters(model):
    """计算模型的可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":

    # 实例化教师模型（nf=True表示教师模型）
    teacher_model = Model()
    teacher_params = count_model_parameters(teacher_model.net)
    print(f"教师模型（ReversibleGraphNet）参数量: {teacher_params}")

    # ---------------------- 学生模型参数量计算 ----------------------

    # 实例化学生模型（nf=False表示学生模型）
    student = Model(nf=not c.asymmetric_student, channels_hidden=c.channels_hidden_student, n_blocks=c.n_st_blocks)
    student_params = count_model_parameters(student.net)
    print(f"学生模型（Student）参数量: {student_params}")