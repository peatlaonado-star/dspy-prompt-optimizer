#!/usr/bin/env python3
"""
🧠 DSPy Prompt Optimizer — เครื่องมือหลัก
ใช้ optimize prompt สำหรับ domain ใดก็ได้

วิธีใช้:
    from src.optimizer import PromptOptimizer
    
    optimizer = PromptOptimizer(domain="medical")
    optimizer.add_example(input="...", output="...")
    result = optimizer.optimize()
    print(result.best_prompt)
"""

import dspy
import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class Example:
    """ตัวอย่างงานที่ดี"""
    input_data: Dict[str, str]
    output_data: Dict[str, str]
    score: float = 1.0  # คะแนนคุณภาพ (0-1)


@dataclass
class OptimizeResult:
    """ผลลัพธ์การ optimize"""
    domain: str
    best_prompt: str
    score_before: float
    score_after: float
    improvement: float
    examples_used: int
    optimized_module: Any = None
    
    def to_dict(self):
        return {
            "domain": self.domain,
            "best_prompt": self.best_prompt,
            "score_before": self.score_before,
            "score_after": self.score_after,
            "improvement": self.improvement,
            "examples_used": self.examples_used
        }


class PromptOptimizer:
    """
    เครื่องมือ optimize prompt สำหรับ domain เฉพาะ
    
    ตัวอย่างการใช้:
        optimizer = PromptOptimizer(
            domain="medical",
            model="gpt-4o-mini",
            input_fields=["symptoms", "age"],
            output_fields=["diagnosis", "advice"]
        )
        
        # เพิ่มตัวอย่าง
        optimizer.add_example(
            input_data={"symptoms": "ไข้ ไอ", "age": "30"},
            output_data={"diagnosis": "ไข้หวัด", "advice": "พักผ่อน"}
        )
        
        # Optimize
        result = optimizer.optimize()
        print(result.best_prompt)
    """
    
    def __init__(
        self,
        domain: str,
        model: str = "gpt-4o-mini",
        input_fields: List[str] = None,
        output_fields: List[str] = None,
        task_description: str = ""
    ):
        self.domain = domain
        self.model = model
        self.input_fields = input_fields or ["input"]
        self.output_fields = output_fields or ["output"]
        self.task_description = task_description
        self.examples: List[Example] = []
        
        # Configure DSPy
        self._configure_lm()
        
        # Create dynamic signature
        self._create_signature()
    
    def _configure_lm(self):
        """ตั้งค่า Language Model"""
        if "gpt" in self.model.lower():
            self.lm = dspy.OpenAI(model=self.model, max_tokens=500)
        elif "claude" in self.model.lower():
            self.lm = dspy.Claude(model=self.model, max_tokens=500)
        else:
            # Default to OpenAI
            self.lm = dspy.OpenAI(model=self.model, max_tokens=500)
        
        dspy.settings.configure(lm=self.lm)
    
    def _create_signature(self):
        """สร้าง Signature ตาม input/output fields"""
        
        # สร้าง description
        desc = self.task_description or f"วิเคราะห์ข้อมูลสำหรับโดเมน {self.domain}"
        
        # สร้าง fields dynamically
        fields = {"__doc__": desc}
        
        for field in self.input_fields:
            fields[field] = dspy.InputField(desc=f"ข้อมูลนำเข้า: {field}")
        
        for field in self.output_fields:
            fields[field] = dspy.OutputField(desc=f"ผลลัพธ์: {field}")
        
        # สร้าง Signature class
        self.Signature = type(
            f"{self.domain.capitalize()}Signature",
            (dspy.Signature,),
            fields
        )
        
        # สร้าง module
        self.module = dspy.ChainOfThought(self.Signature)
    
    def add_example(
        self,
        input_data: Dict[str, str],
        output_data: Dict[str, str],
        score: float = 1.0
    ):
        """เพิ่มตัวอย่างงานที่ดี"""
        example = Example(
            input_data=input_data,
            output_data=output_data,
            score=score
        )
        self.examples.append(example)
    
    def add_examples_from_json(self, json_path: str):
        """เพิ่มตัวอย่างจากไฟล์ JSON"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for item in data:
            self.add_example(
                input_data=item.get("input", {}),
                output_data=item.get("output", {}),
                score=item.get("score", 1.0)
            )
    
    def _create_trainset(self) -> List[dspy.Example]:
        """สร้าง training data จากตัวอย่าง"""
        trainset = []
        
        for ex in self.examples:
            # รวม input + output
            data = {**ex.input_data, **ex.output_data}
            
            # สร้าง Example
            example = dspy.Example(**data)
            
            # กำหนด input fields
            example = example.with_inputs(*self.input_fields)
            
            trainset.append(example)
        
        return trainset
    
    def _metric(self, example, pred, trace=None):
        """เกณฑ์วัดคุณภาพ"""
        score = 0.0
        total = len(self.output_fields)
        
        for field in self.output_fields:
            expected = getattr(example, field, "")
            actual = getattr(pred, field, "")
            
            if actual and len(str(actual)) > 5:
                # ตรวจว่ามีข้อมูล
                score += 1.0 / total
                
                # ตรวจความคล้าย (simple contains)
                if expected and str(expected).lower() in str(actual).lower():
                    score += 0.5 / total
        
        return min(score, 1.0)
    
    def optimize(
        self,
        max_bootstrapped_demos: int = 3,
        max_labeled_demos: int = 2,
        num_trials: int = 10
    ) -> OptimizeResult:
        """
        กระบวนการ optimize
        
        Returns:
            OptimizeResult with best prompt and scores
        """
        if len(self.examples) < 3:
            raise ValueError("ต้องมีตัวอย่างอย่างน้อย 3 ชิ้น")
        
        print(f"\n🧠 เริ่ม Optimize Prompt สำหรับโดเมน: {self.domain}")
        print(f"   ตัวอย่าง: {len(self.examples)} ชิ้น")
        print(f"   Model: {self.model}")
        
        # สร้าง training data
        trainset = self._create_trainset()
        
        # แบ่ง train/test
        split = max(1, len(trainset) // 5)
        testset = trainset[:split]
        train_data = trainset[split:]
        
        # ทดสอบก่อน optimize
        print("\n📊 ทดสอบก่อน optimize...")
        pre_scores = []
        for ex in testset:
            result = self.module(**{k: getattr(ex, k) for k in self.input_fields})
            score = self._metric(ex, result)
            pre_scores.append(score)
        
        avg_pre = sum(pre_scores) / len(pre_scores) if pre_scores else 0
        print(f"   คะแนนเฉลี่ย: {avg_pre:.2%}")
        
        # Optimize
        print("\n🔄 กำลัง optimize...")
        from dspy.teleprompt import BootstrapFewShot
        
        optimizer = BootstrapFewShot(
            metric=self._metric,
            max_bootstrapped_demos=max_bootstrapped_demos,
            max_labeled_demos=max_labeled_demos
        )
        
        optimized_module = optimizer.compile(
            self.module,
            trainset=train_data
        )
        
        # ทดสอบหลัง optimize
        print("\n📊 ทดสอบหลัง optimize...")
        post_scores = []
        for ex in testset:
            result = optimized_module(**{k: getattr(ex, k) for k in self.input_fields})
            score = self._metric(ex, result)
            post_scores.append(score)
        
        avg_post = sum(post_scores) / len(post_scores) if post_scores else 0
        print(f"   คะแนนเฉลี่ย: {avg_post:.2%}")
        
        # สร้างผลลัพธ์
        improvement = avg_post - avg_pre
        
        result = OptimizeResult(
            domain=self.domain,
            best_prompt=f"Optimized for {self.domain} domain",
            score_before=avg_pre,
            score_after=avg_post,
            improvement=improvement,
            examples_used=len(self.examples),
            optimized_module=optimized_module
        )
        
        # แสดงผลลัพธ์
        print("\n" + "=" * 60)
        print("🏆 ผลลัพธ์การ Optimize")
        print("=" * 60)
        print(f"   โดเมน: {self.domain}")
        print(f"   ก่อน optimize: {avg_pre:.2%}")
        print(f"   หลัง optimize: {avg_post:.2%}")
        print(f"   พัฒนาขึ้น: {improvement:.2%}")
        
        return result
    
    def save(self, path: str, result: OptimizeResult):
        """บันทึกผลลัพธ์"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        
        # บันทึกโมเดล
        if result.optimized_module:
            model_path = path.replace(".json", "_model.json")
            result.optimized_module.save(model_path)
        
        # บันทึกข้อมูล
        data = {
            "domain": self.domain,
            "model": self.model,
            "input_fields": self.input_fields,
            "output_fields": self.output_fields,
            "task_description": self.task_description,
            "examples": [
                {
                    "input": ex.input_data,
                    "output": ex.output_data,
                    "score": ex.score
                }
                for ex in self.examples
            ],
            "result": result.to_dict()
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 บันทึกแล้ว: {path}")
    
    def load(self, path: str):
        """โหลดโมเดลที่ optimize แล้ว"""
        model_path = path.replace(".json", "_model.json")
        
        if os.path.exists(model_path):
            self.module.load(model_path)
            print(f"✅ โหลดโมเดล: {model_path}")
        else:
            print(f"⚠️ ไม่พบไฟล์โมเดล: {model_path}")
    
    def predict(self, **kwargs) -> Dict[str, str]:
        """ใช้โมเดลทำนาย"""
        result = self.module(**kwargs)
        
        return {
            field: getattr(result, field, "")
            for field in self.output_fields
        }


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

def quick_optimize(
    domain: str,
    examples: List[Dict],
    input_fields: List[str],
    output_fields: List[str],
    model: str = "gpt-4o-mini"
) -> OptimizeResult:
    """
    ฟังก์ชันเร็วสำหรับ optimize
    
    ตัวอย่าง:
        result = quick_optimize(
            domain="legal",
            examples=[
                {"input": {"case": "..."}, "output": {"summary": "..."}},
                ...
            ],
            input_fields=["case"],
            output_fields=["summary"],
        )
    """
    optimizer = PromptOptimizer(
        domain=domain,
        model=model,
        input_fields=input_fields,
        output_fields=output_fields
    )
    
    for ex in examples:
        optimizer.add_example(
            input_data=ex.get("input", {}),
            output_data=ex.get("output", {})
        )
    
    return optimizer.optimize()


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # ตัวอย่าง: โดเมนกฎหมาย
    optimizer = PromptOptimizer(
        domain="legal",
        model="gpt-4o-mini",
        input_fields=["case_text"],
        output_fields=["summary", "key_points", "recommendation"],
        task_description="สรุปคดีกฎหมายและให้คำแนะนำ"
    )
    
    # เพิ่มตัวอย่าง
    optimizer.add_example(
        input_data={"case_text": "โจทก์ฟ้องว่าจำเลยผิดสัญญา..."},
        output_data={
            "summary": "คดีผิดสัญญา โจทก์เรียกค่าเสียหาย",
            "key_points": "1. มีสัญญา 2. จำเลยไม่ปฏิบัติตาม",
            "recommendation": "ควรรวบรวมหลักฐานสัญญา"
        }
    )
    
    optimizer.add_example(
        input_data={"case_text": "คดีที่ดินพิพาท..."},
        output_data={
            "summary": "คดีพิพาทที่ดิน ข้อพิพาทเรื่องกรรมสิทธิ์",
            "key_points": "1. โฉนด 2. การครอบครอง",
            "recommendation": "ตรวจโฉนดและหลักฐานการซื้อขาย"
        }
    )
    
    optimizer.add_example(
        input_data={"case_text": "คดีแรงงานเลิกจ้าง..."},
        output_data={
            "summary": "คดีเลิกจ้างไม่เป็นธรรม",
            "key_points": "1. ไม่มีเหตุผล 2. ไม่จ่ายค่าชดเชย",
            "recommendation": "ยื่นคำร้องต่อศาลแรงงาน"
        }
    )
    
    # Optimize
    result = optimizer.optimize()
    
    # บันทึก
    optimizer.save("models/legal_optimizer.json", result)
