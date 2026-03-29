import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import uuid
import json
import re

# 设置随机种子保证可复现
np.random.seed(42)
random.seed(42)

# ==================== 1. 基础数据定义（保持不变）====================

PRODUCT_CATALOG = [
    {"name": "景德镇陶瓷花瓶", "category": "陶瓷工艺品", "fragile": True, "price_range": (200, 2000)},
    {"name": "iPhone 15 Pro Max", "category": "3C屏幕", "fragile": True, "price_range": (9000, 12000)},
    {"name": "小米电视75寸", "category": "家电", "fragile": True, "price_range": (4000, 8000)},
    {"name": "茅台飞天53度", "category": "酒类", "fragile": True, "price_range": (2500, 3000)},
    {"name": "玻璃茶几", "category": "家具", "fragile": True, "price_range": (800, 2500)},
    {"name": "Switch OLED游戏机", "category": "3C屏幕", "fragile": True, "price_range": (2000, 2500)},
    {"name": "水晶吊灯", "category": "灯具", "fragile": True, "price_range": (1500, 5000)},
    {"name": "Nike Air Force 1", "category": "运动鞋", "fragile": False, "price_range": (700, 1000)},
    {"name": "优衣库羽绒服", "category": "服装", "fragile": False, "price_range": (400, 800)},
    {"name": "Sony WH-1000XM5耳机", "category": "数码配件", "fragile": False, "price_range": (2000, 2500)},
    {"name": "戴森吸尘器V12", "category": "家电", "fragile": False, "price_range": (4000, 5000)},
    {"name": "MacBook Pro 16寸", "category": "电脑", "fragile": True, "price_range": (18000, 25000)},
    {"name": "宜家布艺沙发", "category": "家具", "fragile": False, "price_range": (2000, 4000)},
    {"name": "乐高积木霍格沃茨", "category": "玩具", "fragile": False, "price_range": (3000, 4000)},
    {"name": "Adidas运动T恤", "category": "服装", "fragile": False, "price_range": (150, 300)},
    {"name": "Kindle Paperwhite", "category": "3C屏幕", "fragile": True, "price_range": (1000, 1500)},
    {"name": "海尔冰箱双开门", "category": "家电", "fragile": True, "price_range": (3000, 6000)},
    {"name": "蓝牙耳机Pro", "category": "数码配件", "fragile": False, "price_range": (200, 300)},
]

COMPLAINT_TEMPLATES = {
    "物流破损": [
        "你们这啥破包装啊，{product}碎成渣了，我等着急用！",
        "收到货箱子都烂了，里面{product}屏幕裂了，搞什么啊！",
        "快递暴力运输吧？{product}边角全磕坏了，拒收！",
        "包装箱湿透破损，{product}进水了无法开机，赶紧处理！",
        "外包装大洞，{product}表面划痕严重，这还能用？",
        "刚拆箱就发现{product}碎了，物流单显示已签收但明显摔过",
    ],
    "发错货": [
        "我拍的{product}是黑色的，给我发白色？眼睛瞎了吗？",
        "订单明明写的是256G，这{product}怎么是128G的？发错货了！",
        " completely wrong item！我要的是{product}，这给我寄的啥玩意儿？",
        "SKU不对啊，我下单{product} Pro Max，寄来的是Plus，仓储干嘛吃的？",
        "尺寸完全不对，我买的{product} XL码，这明显是M码，重新发！",
    ],
    "商品质量": [
        "这{product}刚用三天就死机，什么垃圾质量！",
        "{product}材质跟描述完全不一样，塑料感满满，假货吧？",
        "充电有异响，{product}发热严重，质量太差要求退货！",
        "做工粗糙，{product}缝隙那么大，品控怎么过的？",
        "说是正品{product}，结果序列号查不到，欺诈消费者！",
    ],
    "物流时效": [
        "承诺次日达，{product}拖了五天才到，耽误我大事了！",
        "物流显示签收但我根本没收到，{product}去哪了？",
        "卡在转运中心三天不动，{product}我还要不要了？",
        "配送员电话打不通，{product}给我扔门口丢了谁负责？",
        " urgent delivery！{product}急需用，物流太慢了！",
    ],
    "用户预期偏差": [
        "{product}颜色跟图片差太多了，实物好丑，不喜欢",
        "比想象中薄，{product}质量感觉不值这个价，想退",
        "尺寸买大了，{product}穿着不合适，能换货吗？",
        "功能太复杂，{product}老年人不会用，退货吧",
        "没有想象中好用，{product}静音效果一般，不满意",
    ],
    "售后争议-延迟破损申报": [
        "这{product}上周签收的，今天打开发现屏幕碎了（之前出差）",
        "收了货一直忙没拆，今天发现{product}破损，还能换吗？",
        "8天前签的{product}，刚装机发现碎了，外包装扔了但产品有伤",
        "家里人代收的{product}，我今天回来拆开发现破了，超时了吗？",
    ],
    "信息不足": [
        "？",
        "坏了",
        "不同意",
        "垃圾",
        "退货",  # 过于简短，会触发R8
    ],
    "非售后类": [
        "我账户被盗了，有人用我的号买了{product}",
        "发票还没开，{product}的发票我要报销",
        "这个活动规则不对，{product}应该更便宜",
        "优惠券没用上，{product}能退差价吗？",
    ],
    "高危情绪": [
        "我要打315投诉你们！{base_text} 等着收律师函吧！",
        "已经联系工商局了，{base_text} 必须给我十倍赔偿！",
        "不发抖音曝光你们我不姓王，{base_text} 欺骗消费者！",
        "准备起诉了，{base_text} 这就是诈骗！",
        "媒体已经联系好了，{base_text} 等着上热搜吧！",
    ],
    "中危情绪": [
        "{base_text} 这就是欺诈行为！",
        "{base_text} 我要维权到底！",
        "{base_text} 你们这是店大欺客！",
    ]
}

CARRIERS = ["顺丰速运", "京东物流", "中通快递", "圆通速递", "韵达快递", "德邦物流"]
CHANNELS = ["APP在线客服", "电话热线", "微信小程序", "官方网站", "社交媒体微博"]

def generate_sku(product_name):
    """生成模拟SKU"""
    prefix = "".join([c for c in product_name if c.isalnum()][:4]).upper()
    return f"SKU-{prefix}-{random.randint(1000, 9999)}"

def generate_complaint_text(root_cause, product_name, has_high_emotion=False, emotion_level=None):
    """生成带口语化的投诉文本"""
    if root_cause not in COMPLAINT_TEMPLATES:
        root_cause = "用户预期偏差"
    
    base_templates = COMPLAINT_TEMPLATES[root_cause]
    base_text = random.choice(base_templates).format(product=product_name)
    
    # 叠加情绪化表达
    if has_high_emotion and emotion_level == "高危":
        high_templates = COMPLAINT_TEMPLATES["高危情绪"]
        base_text = random.choice(high_templates).format(base_text=base_text)
    elif has_high_emotion and emotion_level == "中危":
        mid_templates = COMPLAINT_TEMPLATES["中危情绪"]
        base_text = random.choice(mid_templates).format(base_text=base_text)
    
    # 添加一些随机口语词
    fillers = ["真的", "太", "简直", "完全", "根本"]
    if random.random() > 0.5 and root_cause not in ["信息不足"]:
        base_text = base_text.replace("，", f"，{random.choice(fillers)}", 1)
    
    return base_text

def simulate_decision_tree(row):
    """
    完全按照决策树R1-R14规则实现的模拟器
    返回：root_cause, responsible_dept, priority, sla_hours, rules_triggered, monitoring_tags
    """
    rules_triggered = []
    monitoring_tags = []
    
    # ========== 第零层：全局前置检查 ==========
    
    # R13: 跨订单批量投诉识别（基于预计算字段）
    if row.get('similar_complaint_count_24h', 1) >= 2 and row.get('bulk_flag', False):
        rules_triggered.append("R13")
        monitoring_tags.append("BULK-批量投诉")
    
    # R8: 异常输入前置拦截
    text = str(row.get('complaint_text', ''))
    if (not text or len(text.strip()) < 5 or 
        re.search(r'[^\w\s\u4e00-\u9fa5.,;:!?，。；：！？]', text) is None and len(text) < 3):
        rules_triggered.append("R8")
        return ("信息不足", "客服部-回访组", "P2-普通", 24, rules_triggered, monitoring_tags + ["DATA_QUALITY"])
    
    # 非售后域分流（第零层）
    non_after_sales_keywords = ["账户被盗", "支付异常", "发票", "活动规则", "优惠券没用"]
    if any(kw in text for kw in non_after_sales_keywords):
        return ("非售后类-系统转接", "对应业务专业组", "P2-普通", 24, [], [])
    
    # ========== 第一层：问题类型识别 ==========
    
    # 准备变量
    logistics_status = row.get('logistics_status')
    receipt_time = row.get('receipt_time')
    complaint_time = row.get('complaint_time')
    outbound_time = row.get('outbound_time')
    pickup_time = row.get('pickup_time')
    price = row.get('price', 0)
    fragile = row.get('fragile_flag', False)
    
    # R9: 物流状态缺失值仲裁
    effective_logistics_status = logistics_status
    if logistics_status is None or pd.isna(logistics_status):
        rules_triggered.append("R9")
        if any(kw in text for kw in ["碎", "破", "裂", "坏"]):
            effective_logistics_status = "已签收"  # 视为刚签收
            monitoring_tags.append("R9-缺失值假设")
        elif any(kw in text for kw in ["未收到", "丢了", "去哪了"]):
            effective_logistics_status = "运输中"
        else:
            effective_logistics_status = "未知"
    
    # R11: 证据冲突预处理（影响时空判断）
    evi_conflict = None
    has_image = bool(row.get('image_urls')) and str(row.get('image_urls')) != '[]'
    
    if has_image:
        # 模拟CV识别结果（实际应由外部CV服务提供）
        cv_sku_correct = row.get('cv_sku_match', True)  # 默认True
        cv_package_damaged = row.get('cv_package_damaged', False)
        
        if cv_sku_correct and "发错" in text:
            evi_conflict = "EVI-认知偏差"
            monitoring_tags.append("EVI-认知偏差")
        elif not cv_package_damaged and any(kw in text for kw in ["破", "碎"]):
            evi_conflict = "EVI-真伪待核"
            monitoring_tags.append("EVI-真伪待核")
            # R11时空修正：如果系统签收>3天但图片显示当日拍摄，覆盖签收时间
            if receipt_time and (complaint_time - receipt_time).days > 3:
                # 模拟图片含当日报纸的情况
                if row.get('image_has_today_date', False):
                    rules_triggered.append("R11")
                    receipt_time = complaint_time - timedelta(hours=1)  # 强制覆盖
                    monitoring_tags.append("R11-时间覆盖")
    
    # 第一层主逻辑：严格互斥层级判断
    
    # 1. 发错货（R1仲裁：即使文本含破损也优先发错货）
    wrong_sku = row.get('wrong_sku', False) or row.get('sku_code') != row.get('order_sku_code')
    if wrong_sku:
        root_cause = "发错货"
        rules_triggered.append("R1")
    
    # 2. 售后争议-延迟破损申报（R3时空隔离）
    elif (effective_logistics_status == "已签收" and receipt_time and 
          (complaint_time - receipt_time).days > 7 and
          any(kw in text for kw in ["碎", "破", "裂", "压坏"])):
        root_cause = "售后争议-延迟破损申报"
        rules_triggered.append("R3")
    
    # 3. 物流时效（R2仲裁：时效与破损并存时破损优先，所以这里排除破损）
    elif (any(kw in text for kw in ["时效", "慢", "延迟", "未按时", "等"]) and
          not any(kw in text for kw in ["碎", "破", "裂", "坏", "质量", "瑕疵"])):
        root_cause = "物流时效"
        rules_triggered.append("R2")
    
    # 4. 物流破损（R4倾向保护 + R14数据收集）
    elif (any(kw in text for kw in ["破损", "摔坏", "压坏", "进水", "变形", "碎", "裂"]) and
          (effective_logistics_status == "运输中" or
           (effective_logistics_status == "已签收" and receipt_time and 
            (complaint_time - receipt_time) < timedelta(hours=72)) or
           (evi_conflict == "EVI-真伪待核" and receipt_time and 
            (complaint_time - receipt_time) < timedelta(hours=120)) or
           (has_image and row.get('cv_package_damaged', False)))):
        root_cause = "物流破损"
        if receipt_time and (complaint_time - receipt_time) < timedelta(hours=48):
            rules_triggered.append("R4")  # 倾向保护标记
    
    # 5. 商品质量（R4质量vs物流难辨仲裁）
    elif (any(kw in text for kw in ["不工作", "故障", "瑕疵", "材质不符", "假货", "异响", "无法使用", "死机"]) and
          ((effective_logistics_status == "已签收" and receipt_time and 
            (complaint_time - receipt_time) > timedelta(hours=48)) or
           (has_image and not row.get('cv_package_damaged', False)) or
           evi_conflict == "EVI-认知偏差")):
        root_cause = "商品质量"
    
    # 6. 强制兜底（R8）
    else:
        root_cause = "用户预期偏差"
        monitoring_tags.append("MONITOR-规则盲区")
    
    # ========== 第二层：责任部门判定 ==========
    
    dept = ""
    recourse_tag = "N/A"
    
    if root_cause == "发错货":
        dept = "仓储质检组"
        recourse_tag = "内部损耗-拣货错误"
    
    elif root_cause == "售后争议-延迟破损申报":
        dept = "客服部-专家组"
        recourse_tag = "争议待判-需举证责任"
    
    elif root_cause == "物流时效":
        dept = "物流承运商"
        recourse_tag = "时效违约金"
    
    elif root_cause == "物流破损":
        # R14: 承运商责任时段精确仲裁
        rules_triggered.append("R14")
        if pickup_time and outbound_time:
            pickup_delay = (pickup_time - outbound_time).total_seconds() / 3600  # 小时
            transit_time = (receipt_time - pickup_time).total_seconds() / 3600 if receipt_time else 0
            
            if pickup_delay > 2:
                dept = "物流承运商（揽收）"
                recourse_tag = "可向承运商追偿-揽收"
            elif (outbound_time < complaint_time - timedelta(hours=4) and 
                  pickup_delay < 1 and transit_time > 12):
                dept = "物流承运商（长途运输段）"
                recourse_tag = "可向承运商追偿-长途"
            else:
                dept = "仓储质检组（出库短驳段）"
                recourse_tag = "内部损耗-出库破损"
        else:
            dept = "物流承运商"  # 缺省
    
    elif root_cause == "商品质量":
        # R13批量事故检查
        if "BULK-批量投诉" in monitoring_tags:
            dept = "供应商/采购-批量事故组"
            monitoring_tags.append("批量质量事故")
        else:
            # 模拟批次投诉率检查（随机5%概率触发）
            if random.random() < 0.05:
                dept = "供应商/采购-批量事故组"
            else:
                dept = "供应商/采购-个案处理组"
        recourse_tag = "供应商质保金扣除"
    
    elif root_cause == "用户预期偏差":
        dept = "客服部"
        if evi_conflict == "EVI-认知偏差":
            monitoring_tags.append("用户教育案例-SKU认知偏差")
    
    # ========== 第三层：优先级升维规则（R6严格顺序） ==========
    
    # 前置计算
    emotion_level = row.get('emotion_level', '正常')
    repeat_flag = row.get('repeat_complaint', False)
    high_value = price > 5000
    
    # R6严格顺序判定：
    
    # 1. P0-紧急-重复投诉（R7叠加）
    if repeat_flag and emotion_level == "高危":
        priority = "P0-紧急-重复投诉"
        sla = 2
        rules_triggered.append("R7")
        dept = "客服部-投诉专家组"  # R7强制覆盖责任部门

    # 2. P0-紧急（高危 + 物理条件）
    elif (emotion_level == "高危" and 
        (fragile or high_value or root_cause in ["物流破损", "商品质量"])):
        priority = "P0-紧急"
        sla = 2
    
    # 3. P1-高优-重复投诉
    elif repeat_flag:
        priority = "P1-高优-重复投诉"
        sla = 4
    
    # 4. P1-高优-物理损坏
    elif (fragile or high_value) and root_cause in ["物流破损", "商品质量"]:
        priority = "P1-高优-物理损坏"
        sla = 4
    
    # 5. P1-高优-争议处理（R10保护）
    elif root_cause == "售后争议-延迟破损申报" and (fragile or high_value):
        priority = "P1-高优-争议处理"
        sla = 4
        rules_triggered.append("R10")
        if high_value:
            dept = "客服部-高价值客户组"  # R10覆盖部门
    
    # 6. P1-高优-情绪化（R12解耦）
    elif emotion_level in ["中危", "高危"]:
        priority = "P1-高优"
        sla = 4
        rules_triggered.append("R12")
    
    # 7. P2-普通
    else:
        priority = "P2-普通"
        sla = 24
    
    # 系统动作标记
    if priority.startswith("P0"):
        monitoring_tags.append("先赔付后追责")
    if root_cause == "售后争议-延迟破损申报" or "BULK-批量投诉" in monitoring_tags:
        monitoring_tags.append("冻结自动退款")
    
    return root_cause, dept, priority, sla, rules_triggered, monitoring_tags

# ==================== 2. 生成200条数据（含完整字段）====================

records = []

# 生成5条边界案例
boundary_configs = [
    {
        "id": "BOUND_R13",
        "user_id": "U_TEST_001",
        "scenario": "R13-批量投诉",
        "count": 3,
        "config": {
            "product": {"name": "蓝牙耳机Pro", "category": "数码配件", "fragile": False, "price": 299},
            "root_cause": "商品质量",
            "text": "这蓝牙耳机无法开机，完全没反应",
            "bulk_flag": True,
            "similar_count": 3,
            "hours_apart": 2
        }
    },
    {
        "id": "BOUND_R11_R9",
        "user_id": "U_TEST_002",
        "scenario": "R11+R9-证据冲突+缺失值",
        "count": 1,
        "config": {
            "product": {"name": "iPhone 15 Pro", "category": "3C屏幕", "fragile": True, "price": 8999},
            "root_cause": "发错货",
            "text": "你们发错货了！我要的是iPhone 15 Pro，这明显不对！",
            "logistics_status": None,  # R9触发
            "cv_sku_match": True,  # R11触发：实际正确
            "wrong_sku": False  # 实际没错
        }
    },
    {
        "id": "BOUND_R07_R12",
        "user_id": "U_TEST_003",
        "scenario": "R7+R12-重复+高危情绪",
        "count": 1,
        "config": {
            "product": {"name": "景德镇陶瓷花瓶", "category": "陶瓷工艺品", "fragile": True, "price": 699},
            "root_cause": "物流破损",
            "text": "补发的还是碎的！你们故意欺诈，我要打315曝光到抖音！",
            "repeat": True,
            "emotion": "高危",
            "fragile": True
        }
    },
    {
        "id": "BOUND_R10",
        "user_id": "U_TEST_004",
        "scenario": "R10-高价值延迟申报",
        "count": 1,
        "config": {
            "product": {"name": "Sony 75寸电视", "category": "家电", "fragile": True, "price": 12999},
            "root_cause": "售后争议-延迟破损申报",
            "text": "今天开箱发现屏幕碎了，外包装有凹陷（10天前签收的，一直出差）",
            "delay_days": 10,
            "high_value": True
        }
    },
    {
        "id": "BOUND_R14",
        "user_id": "U_TEST_005",
        "scenario": "R14-时段责任切割",
        "count": 1,
        "config": {
            "product": {"name": "玻璃茶几", "category": "家具", "fragile": True, "price": 1500},
            "root_cause": "物流破损",
            "text": "茶几腿断了，外包装湿透破损，明显是运输摔的！",
            "pickup_delay_hours": 2.5,  # 揽收延迟2.5小时
            "outbound_hours_ago": 48,
            "transit_hours": 20
        }
    }
]

base_time = datetime.now()

# 生成边界案例
for case in boundary_configs:
    cfg = case["config"]
    for i in range(case["count"]):
        product = cfg.get("product", {})
        price = product.get('price', 1000)
        
        # 时间计算
        complaint_time = base_time - timedelta(days=random.randint(1, 5))
        
        if case["scenario"] == "R13-批量投诉":
            complaint_time = base_time - timedelta(hours=i*cfg.get('hours_apart', 2))
            receipt_time = complaint_time - timedelta(days=2)
        elif case["scenario"] == "R10-高价值延迟申报":
            receipt_time = complaint_time - timedelta(days=cfg.get('delay_days', 10))
        elif case["scenario"] == "R14-时段责任切割":
            receipt_time = complaint_time - timedelta(hours=2)
        else:
            receipt_time = complaint_time - timedelta(days=random.randint(1, 3))
        
        outbound_time = receipt_time - timedelta(hours=cfg.get('outbound_hours_ago', 48))
        pickup_time = outbound_time + timedelta(hours=cfg.get('pickup_delay_hours', 2.5))
        
        # 特殊字段
        logistics_status = cfg.get('logistics_status', '已签收' if case["scenario"] != "R11+R9" else None)
        
        record = {
            "order_id": f"{case['id']}_{i+1}",
            "user_id": case["user_id"],
            "product_name": product.get('name', '未知商品'),
            "category_l3": product.get('category', '其他'),
            "price": price,
            "fragile_flag": product.get('fragile', False),
            "sku_code": "SKU-TEST-001",
            "order_sku_code": "SKU-TEST-001" if not cfg.get('wrong_sku', False) else "SKU-TEST-002",
            "complaint_text": cfg.get('text', '有问题'),
            "image_urls": json.dumps(["http://example.com/img.jpg"]) if case["scenario"] in ["R11+R9", "R07+R12"] else json.dumps([]),
            "complaint_time": complaint_time,
            "channel": random.choice(CHANNELS),
            "logistics_status": logistics_status,
            "receipt_time": receipt_time,
            "outbound_time": outbound_time,
            "pickup_time": pickup_time,
            "carrier_name": random.choice(CARRIERS),
            "similar_complaint_count_24h": cfg.get('similar_count', 1),
            "bulk_flag": cfg.get('bulk_flag', False),
            "repeat_complaint": cfg.get('repeat', False),
            "emotion_level": cfg.get('emotion', '正常'),
            "wrong_sku": cfg.get('wrong_sku', False),
            "cv_sku_match": cfg.get('cv_sku_match', True),
            "cv_package_damaged": cfg.get('cv_package_damaged', case["scenario"] == "R14-时段责任切割"),
            "image_has_today_date": False,
            "scenario_tag": case["scenario"]
        }
        records.append(record)

# ==================== 修正后的195条常规案例生成逻辑 ====================

for i in range(195):
    user_id = f"U{random.randint(10000, 99999)}"
    product = random.choice(PRODUCT_CATALOG)
    
    # 业务比例控制（累积概率区间法）
    rand = random.random()
    is_bulk = random.random() < 0.03  # 3%批量投诉
    
    if is_bulk:
        root_cause = "商品质量"
        similar_count = random.randint(2, 4)
    else:
        similar_count = 1
        damage_prob = 0.30 if product['fragile'] else 0.05
        
        # 严格的累积概率判定（确保互斥且总和100%）
        if rand < damage_prob:
            root_cause = "物流破损"
        elif rand < damage_prob + 0.15:  # 15%发错货
            root_cause = "发错货"
        elif rand < damage_prob + 0.15 + 0.10:  # 10%质量
            root_cause = "商品质量"
        elif rand < damage_prob + 0.15 + 0.10 + 0.15:  # 15%时效
            root_cause = "物流时效"
        elif rand < damage_prob + 0.15 + 0.10 + 0.15 + 0.05:  # 5%延迟申报
            # 仅易碎品真正进入延迟申报，非易碎品转移到预期偏差
            root_cause = "售后争议-延迟破损申报" if product['fragile'] else "用户预期偏差"
        elif rand < damage_prob + 0.15 + 0.10 + 0.15 + 0.05 + 0.05:  # 5%信息不足
            root_cause = "信息不足"
        else:
            # 剩余概率：易碎品约20%，非易碎品约50%
            root_cause = "用户预期偏差"
    
    # 价格与属性
    price = random.randint(*product['price_range'])
    fragile = product['fragile']
    
    # ===== 修正核心：SKU一致性控制 =====
    wrong_sku_flag = (root_cause == "发错货")
    base_sku = generate_sku(product['name'])
    actual_sku = base_sku
    # 关键修正：只有当发错货时，order_sku才不同；否则必须相同！
    order_sku = generate_sku(product['name'] + "X") if wrong_sku_flag else base_sku
    
    # 时间线生成
    complaint_time = datetime.now() - timedelta(days=random.randint(0, 30))
    
    if root_cause == "售后争议-延迟破损申报":
        receipt_time = complaint_time - timedelta(days=random.randint(8, 15))
    else:
        receipt_time = complaint_time - timedelta(days=random.randint(0, 3))
    
    outbound_time = receipt_time - timedelta(days=random.randint(1, 3))
    pickup_time = outbound_time + timedelta(hours=random.randint(0, 4))
    
    # R9测试：5%缺失物流状态
    logistics_status = None if random.random() < 0.05 else ("已签收" if complaint_time > receipt_time else "运输中")
    
    # 情绪分布：高危5%，中危15%，正常80%
    emotion_rand = random.random()
    emotion = "高危" if emotion_rand < 0.05 else "中危" if emotion_rand < 0.20 else "正常"
    
    # 重复投诉10%
    is_repeat = random.random() < 0.10
    
    # 生成投诉文本
    text = generate_complaint_text(root_cause, product['name'], emotion != "正常", emotion)
    
    # CV识别结果模拟（用于R11证据冲突）
    cv_sku_match = not wrong_sku_flag  # 如果发错货，CV识别为不匹配；否则匹配
    cv_package_damaged = (root_cause == "物流破损" and random.random() > 0.3)
    
    records.append({
        "order_id": f"ORD{str(len(records)).zfill(6)}",
        "user_id": user_id,
        "product_name": product['name'],
        "category_l3": product['category'],
        "price": price,
        "fragile_flag": fragile,
        "sku_code": actual_sku,        # 实际发出的SKU
        "order_sku_code": order_sku,   # 订单应发SKU（关键修正点）
        "complaint_text": text,
        "image_urls": json.dumps(["http://example.com/img.jpg"] if random.random() > 0.2 else []),
        "complaint_time": complaint_time,
        "channel": random.choice(CHANNELS),
        "logistics_status": logistics_status,
        "receipt_time": receipt_time,
        "outbound_time": outbound_time,
        "pickup_time": pickup_time,
        "carrier_name": random.choice(CARRIERS),
        "similar_complaint_count_24h": similar_count,
        "bulk_flag": is_bulk,
        "repeat_complaint": is_repeat,
        "emotion_level": emotion,
        "wrong_sku": wrong_sku_flag,  # 显式标记是否发错货
        "cv_sku_match": cv_sku_match,
        "cv_package_damaged": cv_package_damaged,
        "image_has_today_date": False,
        "scenario_tag": "常规案例"
    })

# ==================== 3. 运行决策树并输出 ====================

df = pd.DataFrame(records)

# 应用决策树
results = df.apply(lambda row: simulate_decision_tree(row), axis=1)
df['root_cause'] = [r[0] for r in results]
df['responsible_dept'] = [r[1] for r in results]
df['priority'] = [r[2] for r in results]
df['sla_hours'] = [r[3] for r in results]
df['rules_applied'] = [",".join(r[4]) for r in results]
df['monitoring_tags'] = [",".join(r[5]) for r in results]

# 字段排序（符合Schema）
output_columns = [
    'order_id', 'user_id', 'product_name', 'category_l3', 'price', 'fragile_flag',
    'sku_code', 'order_sku_code', 'complaint_text', 'image_urls', 'complaint_time',
    'channel', 'logistics_status', 'receipt_time', 'outbound_time', 'pickup_time',
    'carrier_name', 'similar_complaint_count_24h',
    'root_cause', 'responsible_dept', 'priority', 'sla_hours', 
    'rules_applied', 'monitoring_tags', 'scenario_tag'
]

df_final = df[output_columns]

# 保存
output_file = "D:\\Users\\liuyuxuan\\EcommerceAftersalesAI\\02-Data\\complaints.csv"
df_final.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✅ 成功生成200条模拟数据（含5条边界案例）")
print(f"📁 文件保存至: {output_file}")
print(f"\n📊 根因类型分布：\n{df_final['root_cause'].value_counts()}")
print(f"\n📊 优先级分布：\n{df_final['priority'].value_counts()}")
print(f"\n📊 责任部门分布：\n{df_final['responsible_dept'].value_counts()}")

print(f"\n🔍 边界案例决策结果验证：")
boundary_df = df_final[df_final['scenario_tag'] != '常规案例']
for _, row in boundary_df.iterrows():
    print(f"\n【{row['scenario_tag']}】{row['order_id']}")
    print(f"  用户：{row['user_id']} | 商品：{row['product_name']}")
    print(f"  决策：{row['root_cause']} → {row['responsible_dept']}")
    print(f"  优先级：{row['priority']}（SLA:{row['sla_hours']}h）")
    print(f"  触发规则：{row['rules_applied']}")
    print(f"  监控标记：{row['monitoring_tags']}")

# 一致性检查
print(f"\n✅ 一致性检查：")
print(f"  - P0级订单数：{len(df_final[df_final['priority'].str.startswith('P0')])}")
print(f"  - 延迟申报且高价值保持P1的订单数：{len(df_final[(df_final['root_cause']=='售后争议-延迟破损申报') & (df_final['price']>5000) & (df_final['priority']=='P1-高优-争议处理')])}")
print(f"  - R14时段切割生效数：{df_final['rules_applied'].str.contains('R14').sum()}")
print(f"  - R11证据冲突标记数：{df_final['monitoring_tags'].str.contains('EVI').sum()}")