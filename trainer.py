"""
训练模块 - 双塔匹配模型训练
Training Module for Dual-Tower Matching Network
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import XLMRobertaTokenizer, get_linear_schedule_with_warmup
from typing import Dict, List, Optional
import logging
from tqdm import tqdm
import os
from datetime import datetime

from models import DualTowerMatchingNetwork, MatchingLoss
from data_processor import (
    MatchingDataset, DataCollator, create_sample_data,
    VectorDatabase, KnowledgeGraph, RAGRetriever
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Trainer:
    """训练器"""

    def __init__(
        self,
        model: DualTowerMatchingNetwork,
        tokenizer: XLMRobertaTokenizer,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader = None,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        num_epochs: int = 10,
        warmup_ratio: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        output_dir: str = "./checkpoints",
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.output_dir = output_dir
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs

        os.makedirs(output_dir, exist_ok=True)

        # 优化器
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)

        # 学习率调度器
        total_steps = len(train_dataloader) * num_epochs // gradient_accumulation_steps
        warmup_steps = int(total_steps * warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # 损失函数
        self.criterion = MatchingLoss()

        # 训练记录
        self.train_history = {"loss": [], "val_loss": [], "val_accuracy": []}

    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")

        for step, batch in enumerate(progress_bar):
            # 移动到设备
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # 前向传播
            outputs = self.model(
                demand_input_ids=batch["demand_input_ids"],
                demand_attention_mask=batch["demand_attention_mask"],
                supply_input_ids=batch["supply_input_ids"],
                supply_attention_mask=batch["supply_attention_mask"],
                skill_category_ids=batch["skill_category_ids"]
            )

            # 计算损失
            losses = self.criterion(outputs, batch["labels"])
            loss = losses["total_loss"] / self.gradient_accumulation_steps

            # 反向传播
            loss.backward()

            if (step + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += losses["total_loss"].item()
            num_batches += 1

            progress_bar.set_postfix({
                "loss": f"{losses['total_loss'].item():.4f}",
                "match_loss": f"{losses['matching_loss'].item():.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
            })

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """评估模型"""
        if self.val_dataloader is None:
            return {}

        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        for batch in tqdm(self.val_dataloader, desc="Evaluating"):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            outputs = self.model(
                demand_input_ids=batch["demand_input_ids"],
                demand_attention_mask=batch["demand_attention_mask"],
                supply_input_ids=batch["supply_input_ids"],
                supply_attention_mask=batch["supply_attention_mask"],
                skill_category_ids=batch["skill_category_ids"]
            )

            losses = self.criterion(outputs, batch["labels"])
            total_loss += losses["total_loss"].item()

            # 计算准确率
            predictions = (outputs["score"] > 0.5).float()
            correct += (predictions == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

        avg_loss = total_loss / len(self.val_dataloader)
        accuracy = correct / total

        return {"val_loss": avg_loss, "val_accuracy": accuracy}

    def train(self) -> Dict[str, List[float]]:
        """完整训练流程"""
        logger.info(f"Starting training for {self.num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Train batches: {len(self.train_dataloader)}")

        best_val_loss = float("inf")

        for epoch in range(self.num_epochs):
            # 训练
            train_loss = self.train_epoch(epoch)
            self.train_history["loss"].append(train_loss)

            logger.info(f"Epoch {epoch+1}/{self.num_epochs} - Train Loss: {train_loss:.4f}")

            # 评估
            if self.val_dataloader is not None:
                val_metrics = self.evaluate()
                self.train_history["val_loss"].append(val_metrics["val_loss"])
                self.train_history["val_accuracy"].append(val_metrics["val_accuracy"])

                logger.info(
                    f"Val Loss: {val_metrics['val_loss']:.4f}, "
                    f"Val Accuracy: {val_metrics['val_accuracy']:.4f}"
                )

                # 保存最佳模型
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    self.save_checkpoint("best_model.pt")
                    logger.info("Saved best model")

            # 定期保存检查点
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")

        # 保存最终模型
        self.save_checkpoint("final_model.pt")

        return self.train_history

    def save_checkpoint(self, filename: str):
        """保存检查点"""
        filepath = os.path.join(self.output_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_history": self.train_history
        }, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.train_history = checkpoint.get("train_history", self.train_history)
        logger.info(f"Checkpoint loaded from {filepath}")


def main():
    """主训练函数"""
    # 配置
    config = {
        "model_name": "xlm-roberta-base",
        "max_length": 256,
        "batch_size": 8,
        "learning_rate": 2e-5,
        "num_epochs": 10,
        "output_dir": "./checkpoints"
    }

    # 初始化tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = XLMRobertaTokenizer.from_pretrained(config["model_name"])

    # 创建示例数据
    logger.info("Creating sample data...")
    demands, supplies, labels = create_sample_data()

    # 创建数据集
    dataset = MatchingDataset(
        demand_data=demands,
        supply_data=supplies,
        labels=labels,
        tokenizer=tokenizer,
        max_length=config["max_length"]
    )

    # 创建DataLoader
    train_dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=DataCollator()
    )

    # 初始化模型
    logger.info("Initializing model...")
    model = DualTowerMatchingNetwork(
        model_name=config["model_name"],
        hidden_size=768,
        output_size=256,
        num_skill_categories=50
    )

    # 创建训练器
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        val_dataloader=None,  # 示例中没有验证集
        learning_rate=config["learning_rate"],
        num_epochs=config["num_epochs"],
        output_dir=config["output_dir"]
    )

    # 开始训练
    logger.info("Starting training...")
    history = trainer.train()

    logger.info("Training completed!")
    return history


if __name__ == "__main__":
    main()
