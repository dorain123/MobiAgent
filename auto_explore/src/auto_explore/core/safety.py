from __future__ import annotations

from typing import Iterable, Optional


SENSITIVE_ACTION_KEYWORDS = (
    "发送",
    "发消息",
    "发给",
    "确认发送",
    "私信",
    "发布",
    "发表评论",
    "提交评论",
    "确认转发",
    "立即转发",
    "支付",
    "付款",
    "收银台",
    "结算",
    "去结算",
    "下单",
    "下订单",
    "提交订单",
    "确认订单",
    "立即下单",
    "立即支付",
    "去支付",
    "确认支付",
    "预订并支付",
    "预订",
    "订票",
    "订酒店",
    "提交预订",
    "确认预订",
    "立即预订",
    "叫车",
    "打车",
    "呼叫",
    "呼叫车辆",
    "呼叫网约车",
    "确认用车",
    "提交叫车",
    "支付车费",
    "开始导航",
    "发起导航",
    "立即导航",
    "购买保险",
    "开通会员",
    "充值",
    "send",
    "post",
    "publish",
    "submit comment",
    "payment",
    "pay",
    "checkout",
    "place order",
    "submit order",
    "confirm order",
    "book now",
    "reserve now",
    "confirm booking",
    "buy",
    "purchase",
    "call car",
    "hail ride",
    "start navigation",
)

SENSITIVE_INPUT_CONTEXT_KEYWORDS = (
    "真实姓名",
    "姓名",
    "身份证",
    "证件号",
    "手机号",
    "手机号码",
    "联系人",
    "乘机人",
    "入住人",
    "车牌号",
    "银行卡",
    "支付密码",
    "name",
    "id card",
    "phone",
    "contact",
    "passenger",
    "guest",
    "license plate",
    "bank card",
    "payment password",
)


def _iter_texts(texts: Iterable[object]) -> Iterable[str]:
    for text in texts:
        if text is None:
            continue
        value = str(text).strip()
        if value:
            yield value


def find_sensitive_action_reason(*texts: object) -> Optional[str]:
    for text in _iter_texts(texts):
        lowered = text.lower()
        for keyword in SENSITIVE_ACTION_KEYWORDS:
            keyword_lower = keyword.lower()
            if keyword in text or keyword_lower in lowered:
                return f"sensitive_action:{keyword}"
    return None


def find_sensitive_input_context_reason(*texts: object) -> Optional[str]:
    for text in _iter_texts(texts):
        lowered = text.lower()
        for keyword in SENSITIVE_INPUT_CONTEXT_KEYWORDS:
            keyword_lower = keyword.lower()
            if keyword in text or keyword_lower in lowered:
                return f"sensitive_input:{keyword}"
    return None


__all__ = [
    "SENSITIVE_ACTION_KEYWORDS",
    "SENSITIVE_INPUT_CONTEXT_KEYWORDS",
    "find_sensitive_action_reason",
    "find_sensitive_input_context_reason",
]
