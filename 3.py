"""
网球比赛预测模型 - LSTM为主，多模型对比
输入：序列化数据集
输出：模型训练结果和性能对比
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. LSTM模型定义 ====================
class TennisLSTMModel(nn.Module):
    """网球比赛LSTM预测模型"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3, bidirectional=False):
        super(TennisLSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 注意力机制（可选）
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * (2 if bidirectional else 1), 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )
        
        # 全连接层
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # 二分类输出
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        
        for layer in self.fc:
            if hasattr(layer, 'weight'):
                nn.init.xavier_uniform_(layer.weight)
                if hasattr(layer, 'bias') and layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        x: [batch_size, sequence_length, input_size]
        """
        batch_size = x.size(0)
        
        # LSTM层
        lstm_out, (hidden, cell) = self.lstm(x)
        # lstm_out: [batch_size, seq_len, hidden_size * num_directions]
        
        # 使用最后一个时间步的输出
        if self.bidirectional:
            # 双向LSTM：连接最后两个方向的隐藏状态
            last_output = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            # 单向LSTM：使用最后一个隐藏状态
            last_output = hidden[-1]
        
        # 分类输出
        output = self.fc(last_output)
        return output

# ==================== 2. 其他对比模型 ====================
class TennisRNNModel(nn.Module):
    """RNN对比模型"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super(TennisRNNModel, self).__init__()
        
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
    
    def forward(self, x):
        rnn_out, hidden = self.rnn(x)
        last_output = hidden[-1]
        output = self.fc(last_output)
        return output

class TennisGRUModel(nn.Module):
    """GRU对比模型"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3, bidirectional=False):
        super(TennisGRUModel, self).__init__()
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
    
    def forward(self, x):
        gru_out, hidden = self.gru(x)
        if self.gru.bidirectional:
            last_output = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last_output = hidden[-1]
        output = self.fc(last_output)
        return output

class TennisTransformerModel(nn.Module):
    """Transformer对比模型（简化版）"""
    
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=2, dropout=0.3):
        super(TennisTransformerModel, self).__init__()
        
        self.d_model = d_model
        
        # 输入投影层
        self.input_projection = nn.Linear(input_size, d_model)
        
        # 位置编码
        self.positional_encoding = nn.Parameter(torch.zeros(1, 100, d_model))
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 分类头
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
    
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # 投影到d_model维度
        x = self.input_projection(x)
        
        # 添加位置编码（截断或扩展）
        if seq_len <= self.positional_encoding.shape[1]:
            pos_enc = self.positional_encoding[:, :seq_len, :]
        else:
            # 如果需要更长的序列，扩展位置编码
            pos_enc = self._extend_positional_encoding(seq_len)
        
        x = x + pos_enc
        
        # Transformer编码
        transformer_out = self.transformer_encoder(x)
        
        # 使用CLS token（序列的第一个位置）
        cls_output = transformer_out[:, 0, :]
        
        # 分类
        output = self.fc(cls_output)
        return output
    
    def _extend_positional_encoding(self, seq_len):
        """扩展位置编码以适应更长的序列"""
        # 简单实现：使用正弦余弦位置编码
        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2) * 
                           -(np.log(10000.0) / self.d_model))
        
        pe = torch.zeros(1, seq_len, self.d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        return pe.to(self.positional_encoding.device)

# ==================== 3. 训练器类 ====================
class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, model, model_name, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.model_name = model_name
        self.device = device
        self.model.to(device)
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_f1': [],
            'val_f1': []
        }
        
        print(f"初始化 {model_name} 训练器")
        print(f"模型参数数量: {self.count_parameters():,}")
    
    def count_parameters(self):
        """计算模型参数数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self, train_loader, criterion, optimizer):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        for sequences, targets in tqdm(train_loader, desc=f'{self.model_name} 训练'):
            sequences = sequences.to(self.device)
            targets = targets.squeeze().to(self.device)
            
            # 前向传播
            outputs = self.model(sequences)
            loss = criterion(outputs, targets)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
        
        # 计算指标
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average='macro')
        
        return avg_loss, accuracy, f1
    
    def validate(self, val_loader, criterion):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for sequences, targets in tqdm(val_loader, desc=f'{self.model_name} 验证'):
                sequences = sequences.to(self.device)
                targets = targets.squeeze().to(self.device)
                
                # 前向传播
                outputs = self.model(sequences)
                loss = criterion(outputs, targets)
                
                # 统计
                total_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # 计算指标
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_targets, all_preds)
        precision = precision_score(all_targets, all_preds, average='macro')
        recall = recall_score(all_targets, all_preds, average='macro')
        f1 = f1_score(all_targets, all_preds, average='macro')
        
        # 计算AUC
        try:
            auc = roc_auc_score(all_targets, all_probs)
        except:
            auc = 0.5
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'predictions': all_preds,
            'probabilities': all_probs,
            'targets': all_targets
        }
    
    def train(self, train_loader, val_loader, epochs=20, lr=0.001, 
              patience=5, checkpoint_path=None):
        """完整训练过程"""
        print(f"\n开始训练 {self.model_name}")
        print(f"训练参数: epochs={epochs}, lr={lr}, patience={patience}")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 50)
            
            # 训练
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader, criterion, optimizer)
            
            # 验证
            val_results = self.validate(val_loader, criterion)
            
            # 更新学习率
            scheduler.step(val_results['loss'])
            
            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_loss'].append(val_results['loss'])
            self.history['val_acc'].append(val_results['accuracy'])
            self.history['val_f1'].append(val_results['f1'])
            
            # 打印结果
            print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            print(f"验证 - Loss: {val_results['loss']:.4f}, "
                  f"Acc: {val_results['accuracy']:.4f}, "
                  f"F1: {val_results['f1']:.4f}, "
                  f"AUC: {val_results['auc']:.4f}")
            
            # 早停检查
            if val_results['loss'] < best_val_loss:
                best_val_loss = val_results['loss']
                patience_counter = 0
                
                # 保存最佳模型
                if checkpoint_path:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': best_val_loss,
                        'history': self.history
                    }, checkpoint_path)
                    print(f"✓ 保存最佳模型到 {checkpoint_path}")
            else:
                patience_counter += 1
                print(f"早停计数器: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print("触发早停机制")
                    break
        
        print(f"\n{self.model_name} 训练完成")
        return self.history
    
    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        axes[0].plot(epochs, self.history['train_loss'], 'b-', label='训练损失')
        axes[0].plot(epochs, self.history['val_loss'], 'r-', label='验证损失')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')
        axes[0].set_title(f'{self.model_name} - 损失曲线')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 准确率曲线
        axes[1].plot(epochs, self.history['train_acc'], 'b-', label='训练准确率')
        axes[1].plot(epochs, self.history['val_acc'], 'r-', label='验证准确率')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率')
        axes[1].set_title(f'{self.model_name} - 准确率曲线')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # F1分数曲线
        axes[2].plot(epochs, self.history['train_f1'], 'b-', label='训练F1分数')
        axes[2].plot(epochs, self.history['val_f1'], 'r-', label='验证F1分数')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('F1分数')
        axes[2].set_title(f'{self.model_name} - F1分数曲线')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# ==================== 4. 模型对比分析器 ====================
class ModelComparator:
    """模型性能对比器"""
    
    def __init__(self, models_dict, feature_size):
        """
        models_dict: 模型名称到模型类的映射
        feature_size: 输入特征维度
        """
        self.models_dict = models_dict
        self.feature_size = feature_size
        self.results = {}
        self.trainers = {}
        
        print(f"初始化模型对比器，特征维度: {feature_size}")
        print(f"对比模型: {list(models_dict.keys())}")
    
    def train_all_models(self, train_loader, val_loader, epochs=15, lr=0.001):
        """训练所有模型"""
        print("=" * 60)
        print("开始训练所有对比模型")
        print("=" * 60)
        
        for model_name, model_class in self.models_dict.items():
            print(f"\n{'='*30}")
            print(f"训练模型: {model_name}")
            print(f"{'='*30}")
            
            # 创建模型实例
            if model_name == 'LSTM':
                model = model_class(
                    input_size=self.feature_size,
                    hidden_size=128,
                    num_layers=2,
                    dropout=0.3,
                    bidirectional=True
                )
            elif model_name == 'GRU':
                model = model_class(
                    input_size=self.feature_size,
                    hidden_size=128,
                    num_layers=2,
                    dropout=0.3,
                    bidirectional=True
                )
            elif model_name == 'RNN':
                model = model_class(
                    input_size=self.feature_size,
                    hidden_size=128,
                    num_layers=2,
                    dropout=0.3
                )
            elif model_name == 'Transformer':
                model = model_class(
                    input_size=self.feature_size,
                    d_model=128,
                    nhead=4,
                    num_layers=2,
                    dropout=0.3
                )
            else:
                raise ValueError(f"未知模型类型: {model_name}")
            
            # 创建训练器
            trainer = ModelTrainer(model, model_name)
            self.trainers[model_name] = trainer
            
            # 训练模型
            checkpoint_path = f'best_{model_name.lower()}_model.pth'
            history = trainer.train(
                train_loader, val_loader,
                epochs=epochs, lr=lr,
                patience=5, checkpoint_path=checkpoint_path
            )
            
            # 最终验证
            final_results = trainer.validate(val_loader, nn.CrossEntropyLoss())
            self.results[model_name] = final_results
            
            # 显示结果
            print(f"\n{model_name} 最终结果:")
            print(f"  Loss: {final_results['loss']:.4f}")
            print(f"  Accuracy: {final_results['accuracy']:.4f}")
            print(f"  F1-Score: {final_results['f1']:.4f}")
            print(f"  AUC: {final_results['auc']:.4f}")
            
            # 绘制训练历史
            trainer.plot_training_history()
        
        print("\n" + "=" * 60)
        print("所有模型训练完成!")
        print("=" * 60)
    
    def compare_performance(self):
        """对比所有模型性能"""
        if not self.results:
            print("错误: 没有训练结果可对比")
            return None
        
        print("\n" + "=" * 60)
        print("模型性能对比")
        print("=" * 60)
        
        # 创建对比表格
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Loss': f"{results['loss']:.4f}",
                'Accuracy': f"{results['accuracy']:.4f}",
                'Precision': f"{results['precision']:.4f}",
                'Recall': f"{results['recall']:.4f}",
                'F1-Score': f"{results['f1']:.4f}",
                'AUC': f"{results['auc']:.4f}"
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # 打印表格
        print("\n性能指标对比:")
        print(df_comparison.to_string(index=False))
        
        # 可视化对比
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Loss']
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.results)))
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx//3, idx%3]
            
            model_names = []
            values = []
            
            for model_name, results in self.results.items():
                if metric in results:
                    model_names.append(model_name)
                    values.append(results[metric])
                elif metric == 'Loss':
                    model_names.append(model_name)
                    values.append(results['loss'])
            
            if metric == 'Loss':
                # 损失越低越好
                bars = ax.bar(model_names, values, color=colors[:len(model_names)])
                ax.set_ylabel('损失（越低越好）')
                # 在柱子上显示数值
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.4f}', ha='center', va='bottom')
            else:
                # 其他指标越高越好
                bars = ax.bar(model_names, values, color=colors[:len(model_names)])
                ax.set_ylabel(metric)
                ax.set_ylim([0, 1.05])
                # 在柱子上显示数值
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.4f}', ha='center', va='bottom')
            
            ax.set_title(f'{metric} 对比')
            ax.set_xticklabels(model_names, rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('模型性能综合对比', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # 生成详细的性能报告
        print("\n" + "=" * 60)
        print("详细性能报告")
        print("=" * 60)
        
        # 找出最佳模型（按F1分数）
        best_model_name = max(self.results.items(), key=lambda x: x[1]['f1'])[0]
        best_result = self.results[best_model_name]
        
        print(f"\n🏆 最佳模型: {best_model_name}")
        print(f"  最佳F1分数: {best_result['f1']:.4f}")
        print(f"  最佳准确率: {best_result['accuracy']:.4f}")
        print(f"  最佳AUC: {best_result['auc']:.4f}")
        
        # 各模型相对于最佳模型的提升/下降
        print(f"\n📊 各模型相对于最佳模型({best_model_name})的性能:")
        for model_name, results in self.results.items():
            if model_name != best_model_name:
                f1_diff = results['f1'] - best_result['f1']
                acc_diff = results['accuracy'] - best_result['accuracy']
                
                if f1_diff < 0:
                    print(f"  {model_name}: F1低{abs(f1_diff):.4f}, 准确率低{abs(acc_diff):.4f}")
                else:
                    print(f"  {model_name}: F1高{f1_diff:.4f}, 准确率高{acc_diff:.4f}")
        
        return df_comparison, best_model_name
    
    def analyze_predictions(self):
        """分析各模型的预测结果"""
        print("\n" + "=" * 60)
        print("预测结果分析")
        print("=" * 60)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, (model_name, results) in enumerate(self.results.items()):
            if idx >= 4:
                break
                
            ax = axes[idx]
            
            # 混淆矩阵（风格化）
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(results['targets'], results['predictions'])
            
            # 创建热力图
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Player2 Win', 'Player1 Win'],
                       yticklabels=['Player2 Win', 'Player1 Win'])
            
            ax.set_xlabel('预测标签')
            ax.set_ylabel('真实标签')
            ax.set_title(f'{model_name} - 混淆矩阵\n准确率: {results["accuracy"]:.4f}')
        
        plt.suptitle('各模型混淆矩阵对比', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # 预测概率分布分析
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, (model_name, results) in enumerate(self.results.items()):
            if idx >= 4:
                break
                
            ax = axes[idx]
            
            # 分离两个类别的预测概率
            prob_class0 = [p for p, t in zip(results['probabilities'], results['targets']) if t == 0]
            prob_class1 = [p for p, t in zip(results['probabilities'], results['targets']) if t == 1]
            
            # 绘制概率分布直方图
            ax.hist(prob_class0, bins=20, alpha=0.5, label='Player2 Win', color='blue')
            ax.hist(prob_class1, bins=20, alpha=0.5, label='Player1 Win', color='red')
            
            ax.set_xlabel('预测概率 (Player1 Win)')
            ax.set_ylabel('样本数量')
            ax.set_title(f'{model_name} - 预测概率分布\nAUC: {results["auc"]:.4f}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('各模型预测概率分布对比', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

# ==================== 5. 主函数 ====================
def main():
    """主函数 - 训练并对比所有模型"""
    print("=" * 60)
    print("网球比赛预测模型训练与对比")
    print("=" * 60)
    
    try:
        # 1. 加载之前创建的数据集
        print("1. 加载数据集...")
        from dataset_creation import main as create_dataset
        data_dict = create_dataset()
        
        if data_dict is None:
            print("错误: 无法加载数据集")
            return
        
        # 2. 获取数据加载器
        train_loader = data_dict['train_loader']
        val_loader = data_dict['val_loader']
        feature_cols = data_dict['feature_cols']
        
        if train_loader is None or val_loader is None:
            print("错误: 数据加载器为空")
            return
        
        print(f"   特征维度: {len(feature_cols)}")
        print(f"   训练集批次: {len(train_loader)}")
        print(f"   验证集批次: {len(val_loader)}")
        
        # 3. 定义要对比的模型
        print("\n2. 初始化对比模型...")
        models_dict = {
            'LSTM': TennisLSTMModel,
            'RNN': TennisRNNModel,
            'GRU': TennisGRUModel,
            'Transformer': TennisTransformerModel
        }
        
        # 4. 创建对比器并训练所有模型
        print("\n3. 开始模型训练对比...")
        comparator = ModelComparator(models_dict, len(feature_cols))
        comparator.train_all_models(
            train_loader, val_loader,
            epochs=15,
            lr=0.001
        )
        
        # 5. 对比分析
        print("\n4. 模型性能对比分析...")
        comparison_df, best_model = comparator.compare_performance()
        
        # 6. 深入分析预测结果
        print("\n5. 预测结果深入分析...")
        comparator.analyze_predictions()
        
        # 7. 保存对比结果
        print("\n6. 保存结果...")
        comparison_df.to_csv('model_comparison_results.csv', index=False)
        print(f"   对比结果已保存到: model_comparison_results.csv")
        
        # 获取最佳模型训练器用于后续使用
        best_trainer = comparator.trainers.get(best_model)
        
        if best_trainer:
            print(f"\n🏆 最佳模型 '{best_model}' 已准备就绪")
            print(f"   最佳验证损失: {min(best_trainer.history['val_loss']):.4f}")
            print(f"   最佳验证F1: {max(best_trainer.history['val_f1']):.4f}")
        
        print("\n" + "=" * 60)
        print("模型训练对比完成!")
        print("=" * 60)
        
        return {
            'comparator': comparator,
            'best_model': best_model,
            'best_trainer': best_trainer,
            'comparison_df': comparison_df,
            'data_dict': data_dict
        }
        
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def quick_train_lstm_only():
    """仅快速训练LSTM模型（主推模型）"""
    print("=" * 60)
    print("快速训练LSTM模型")
    print("=" * 60)
    
    try:
        # 1. 加载数据集
        print("1. 加载数据集...")
        from dataset_creation import main as create_dataset
        data_dict = create_dataset()
        
        if data_dict is None:
            print("错误: 无法加载数据集")
            return
        
        # 2. 获取数据
        train_loader = data_dict['train_loader']
        val_loader = data_dict['val_loader']
        feature_cols = data_dict['feature_cols']
        
        # 3. 创建LSTM模型
        print("\n2. 创建LSTM模型...")
        model = TennisLSTMModel(
            input_size=len(feature_cols),
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            bidirectional=True
        )
        
        # 4. 训练模型
        print("\n3. 训练模型...")
        trainer = ModelTrainer(model, "LSTM_Advanced")
        history = trainer.train(
            train_loader, val_loader,
            epochs=20,
            lr=0.001,
            patience=5,
            checkpoint_path='best_lstm_model.pth'
        )
        
        # 5. 评估模型
        print("\n4. 评估模型...")
        final_results = trainer.validate(val_loader, nn.CrossEntropyLoss())
        
        print("\n📊 LSTM模型最终性能:")
        print(f"  损失: {final_results['loss']:.4f}")
        print(f"  准确率: {final_results['accuracy']:.4f}")
        print(f"  F1分数: {final_results['f1']:.4f}")
        print(f"  AUC: {final_results['auc']:.4f}")
        
        # 6. 绘制训练历史
        print("\n5. 可视化训练过程...")
        trainer.plot_training_history()
        
        print("\n" + "=" * 60)
        print("LSTM模型训练完成!")
        print("=" * 60)
        
        return {
            'model': model,
            'trainer': trainer,
            'results': final_results,
            'history': history
        }
        
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # 可以选择运行完整对比或仅训练LSTM
    print("选择运行模式:")
    print("1. 完整模型对比 (LSTM, RNN, GRU, Transformer)")
    print("2. 仅训练LSTM模型")
    
    choice = input("请输入选择 (1 或 2): ").strip()
    
    if choice == "1":
        results = main()
    elif choice == "2":
        results = quick_train_lstm_only()
    else:
        print("无效选择，默认运行完整对比")
        results = main()