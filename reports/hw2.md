# CMU 10-414/714 HW2：神经网络库

官方来源https://dlsyscourse.org/assignments/与dlsyscourse/hw2，基线efd456b97e22fd3ce49d338bad1249a104147816（2026-09-24）。按Q0导入已验收HW1的autograd和数学算子，保留HW2测试、notebook、数据。独立edidada/hw2与hw2.yml。

实现四种初始化器、Linear/Flatten/ReLU/Sequential/SoftmaxLoss、BatchNorm/LayerNorm/Dropout/Residual、稳定LogSumExp/LogSoftmax、SGD momentum及带bias correction的Adam、MNISTDataset/DataLoader/随机翻转裁剪、按官方图示的三残差块MLPResNet。权重先于bias初始化，BN运行量和优化器状态detach，梯度不原地修改，尾批loss按样本数加权。

中央脚本ai_agent_scripts/py/verify_dlsys_hw2.py固定844e8385902183f2f3ddbbb79b4e4312b6930802，执行快照/哈希见ci/verification-source.json。只在Actions执行原测试（含memory_check），独立稳定算子与二阶导、优化器公式、BN状态/模式、DataLoader尾批/空集/重排和加权评估；随后调用默认train_mnist，完整60000/10000样本十轮Adam。不得以计划代替结果；CI与工件目前待核验。

本地仅AST/源码/哈希，不训练或编译。未提交私有mugrade，不宣称课程成绩。clip_grad_norm按手册允许不实现；抽象基类NotImplemented保留。最终结果和限制以langnote验收报告为准。

## 2026-11-30 实现版本结果

9f6c142267a8fc678cc817678818bf93a40af57d运行https://github.com/edidada/dlsys-hw2/actions/runs/46318501858成功，原93/93测试（含内存检查）通过，独立检查全部通过，工件已下载读取。默认完整MNIST60000训练/10000测试、三残差块、100隐藏单元、Adam lr0.001/weight_decay0.001、batch100十轮：最终train error0.01466667/loss0.04812192，test error0.0277/loss0.08930049；逐轮指标见hw2-results.json。

首轮b1bb8fe/run46318396302因float64梯度写回float32参数13失败/80通过；优化器复制梯度并转换到参数dtype修复，不修改原梯度、不放宽测试。报告入库后的最终HEAD仍需复验，最终结果以langnote台账为准。
