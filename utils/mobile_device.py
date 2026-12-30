"""Shared mobile-device operations and model-response utilities.

Device drivers are imported only when the corresponding device is constructed.
"""

import base64
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

MAX_RETRIES = 5
INITIAL_TEMP = 0.0
TEMP_INCREMENT = 0.1
API_TIMEOUT = 30
DEVICE_WAIT_TIME = 0.5
SWIPE_V_START, SWIPE_V_END = 0.3, 0.7
SWIPE_H_START, SWIPE_H_END = 0.3, 0.7


def _load_app_config(filename):
    """从 config 目录加载应用包名配置文件"""
    config_path = Path(__file__).resolve().parents[1] / "runner" / "mobiagent" / "config" / filename
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


class Device(ABC):
    @abstractmethod
    def start_app(self, app):
        pass

    @abstractmethod
    def app_stop(self, package_name):
        pass

    @abstractmethod
    def screenshot(self, path):
        pass

    @abstractmethod
    def click(self, x, y):
        pass

    @abstractmethod
    def input(self, text):
        pass

    @abstractmethod
    def swipe(self, direction):
        pass

    @abstractmethod
    def swipe_with_coords(self, start_x, start_y, end_x, end_y):
        pass

    @abstractmethod
    def keyevent(self, key):
        pass

    @abstractmethod
    def dump_hierarchy(self):
        pass


class AndroidDevice(Device):
    def __init__(self, adb_endpoint=None):
        import uiautomator2 as u2

        super().__init__()
        if adb_endpoint:
            self.d = u2.connect(adb_endpoint)
        else:
            self.d = u2.connect()
        self.app_package_names = _load_app_config("apps_android.json")

    def start_app(self, app):
        package_name = self.app_package_names.get(app)
        if not package_name:
            raise ValueError(f"App '{app}' is not registered with a package name.")
        self.d.app_start(package_name, stop=True)
        time.sleep(3)
        if not self.d.app_wait(package_name, timeout=10):
            raise RuntimeError(f"Failed to start app '{app}' with package '{package_name}'")

    def app_start(self, package_name):
        self.d.app_start(package_name, stop=True)
        time.sleep(DEVICE_WAIT_TIME * 2)
        if not self.d.app_wait(package_name, timeout=10):
            raise RuntimeError(f"Failed to start package '{package_name}'")

    def app_stop(self, package_name):
        self.d.app_stop(package_name)

    def screenshot(self, path):
        self.d.screenshot(path)

    def click(self, x, y):
        self.d.click(x, y)
        time.sleep(DEVICE_WAIT_TIME)

    def clear_input(self):
    # 按下全选（需要 Android 支持 keyevent META_CTRL_ON）
        self.d.shell(['input', 'keyevent', 'KEYCODE_MOVE_END'])
        self.d.shell(['input', 'keyevent', 'KEYCODE_MOVE_HOME'])
        self.d.shell(['input', 'keyevent', 'KEYCODE_DEL'])

    def input(self, text):
        current_ime = self.d.current_ime()
        self.d.shell(['settings', 'put', 'secure', 'default_input_method', 'com.android.adbkeyboard/.AdbIME'])
        time.sleep(DEVICE_WAIT_TIME)
        # add clear text command, depending on 'ADB Keyboard'
        self.d.shell(['am', 'broadcast', '-a', 'ADB_CLEAR_TEXT'])
        time.sleep(0.2)

        charsb64 = base64.b64encode(text.encode('utf-8')).decode('utf-8')
        self.d.shell(['am', 'broadcast', '-a', 'ADB_INPUT_B64', '--es', 'msg', charsb64])
        time.sleep(DEVICE_WAIT_TIME)
        self.d.shell(['settings', 'put', 'secure', 'default_input_method', current_ime])
        # time.sleep(DEVICE_WAIT_TIME)
        # Press Enter key to confirm input
        self.d.shell(['input', 'keyevent', 'KEYCODE_ENTER'])


    def swipe(self, direction, scale=0.5):
        # self.d.swipe_ext(direction, scale)
        # self.d.swipe_ext(direction=direction, scale=scale)
        if direction.lower() == "up":
            self.d.swipe(0.5,SWIPE_V_END,0.5,SWIPE_V_START,duration=0.2)
        elif direction.lower() == "down":
            self.d.swipe(0.5,SWIPE_V_START,0.5,SWIPE_V_END,duration=0.2)
        elif direction.lower() == "left":
            self.d.swipe(SWIPE_H_END,0.5,SWIPE_H_START,0.5,duration=0.2)
        elif direction.lower() == "right":
            self.d.swipe(SWIPE_H_START,0.5,SWIPE_H_END,0.5,duration=0.2)

    def swipe_with_coords(self, start_x, start_y, end_x, end_y):
        """Swipe from (start_x, start_y) to (end_x, end_y)"""
        self.d.swipe(start_x, start_y, end_x, end_y, duration=0.2)

    def keyevent(self, key):
        self.d.keyevent(key)

    def dump_hierarchy(self):
        return self.d.dump_hierarchy()


class HarmonyDevice(Device):
    def __init__(self):
        from hmdriver2.driver import Driver

        super().__init__()
        self.d = Driver()
        self.app_package_names = _load_app_config("apps_harmony.json")

    def start_app(self, app):
        package_name = self.app_package_names.get(app)
        if not package_name:
            raise ValueError(f"App '{app}' is not registered with a package name.")
        self.d.start_app(package_name)
        time.sleep(2)

    def app_start(self, package_name):
        # self.d.start_app(package_name)
        self.d.force_start_app(package_name)
        time.sleep(1.5)

    def app_stop(self, package_name):
        self.d.stop_app(package_name)

    def screenshot(self, path):
        self.d.screenshot(path)

    def click(self, x, y):
        self.d.click(x, y)
        time.sleep(DEVICE_WAIT_TIME)

    def input(self, text):
        from hmdriver2.proto import KeyCode

        self.d.shell("uitest uiInput keyEvent 2072 2017")
        self.d.press_key(2071)
        self.d.input_text(text)
        # Press Enter key to confirm input
        self.d.press_key(KeyCode.ENTER)
        # self.d.press_key(KeyCode.SEND)

    def swipe(self, direction, scale=0.5):
        # self.d.swipe_ext(direction, scale=scale)
        if direction.lower() == "up":
            self.d.swipe(0.5,SWIPE_V_END,0.5,SWIPE_V_START,speed=1000)
        elif direction.lower() == "down":
            self.d.swipe(0.5,SWIPE_V_START,0.5,SWIPE_V_END,speed=1000)
        elif direction.lower() == "left":
            self.d.swipe(SWIPE_H_END,0.5,SWIPE_H_START,0.5,speed=1000)
        elif direction.lower() == "right":
            self.d.swipe(SWIPE_H_START,0.5,SWIPE_H_END,0.5,speed=1000)

    def swipe_with_coords(self, start_x, start_y, end_x, end_y):
        """Swipe from (start_x, start_y) to (end_x, end_y)"""
        # Convert absolute coordinates to normalized coordinates if needed
        # For Harmony Device, swipe expects coordinates in format (x, y, x, y)
        self.d.swipe(start_x, start_y, end_x, end_y, speed=1000)

    def keyevent(self, key):
        self.d.press_key(key)

    def dump_hierarchy(self):
        return self.d.dump_hierarchy()


def call_model_with_validation_retry(client, model, messages, validator_func, max_retries=MAX_RETRIES, max_tokens=256, context="Model"):
    """
    通用模型API调用函数：支持JSON解析 + 自定义校验 + 校验失败自动重试和温度递增

    Args:
        client: OpenAI客户端
        model: 模型名称
        messages: 消息列表
        validator_func: 校验函数，接收解析后的JSON对象，如果校验失败则抛异常
        max_retries: 最大重试次数
        max_tokens: 最大生成Token数
        context: 日志上下文（如"Decider", "Grounder"）

    Returns:
        解析后的 JSON 响应对象（已通过校验）

    Raises:
        Exception: 重试失败或校验一直失败后抛出异常
    """
    temperature = INITIAL_TEMP
    for attempt in range(max_retries):
        try:
            start_time = time.time()
            try:
                messages_preview = json.dumps(messages, ensure_ascii=False, indent=2)
                logging.info(f"{context} messages preview:\n{messages_preview[:2000]}")
            except Exception as e:
                logging.warning(f"Failed to serialize {context} messages for logging: {e}")
            response_str = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                timeout=API_TIMEOUT,
                max_tokens=max_tokens,
            ).choices[0].message.content
            end_time = time.time()
            logging.info(f"[evaluation] {context} time taken: {end_time - start_time:.2f} seconds")
            logging.info(f"{context} response: \n{response_str}")

            # 尝试解析 JSON
            parsed_response = robust_json_loads(response_str)

            # 执行校验函数
            validator_func(parsed_response)

            return parsed_response

        except Exception as e:
            temperature = INITIAL_TEMP + (attempt + 1) * TEMP_INCREMENT
            logging.error(f"{context} 调用或校验失败: {e}, 正在重试 temperature={temperature:.1f}...")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                raise

    raise RuntimeError(f"{context} API calls exhausted after {max_retries} attempts")


def _load_json_from_text(raw_text):
    """尝试从混杂文本中提取 JSON；失败返回 None。"""
    if raw_text is None:
        return None
    if not isinstance(raw_text, str):
        raw_text = str(raw_text)

    text = raw_text.strip()

    def _try_load(candidate):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return None

    # 直接解析
    parsed = _try_load(text)
    if parsed is not None:
        return parsed

    # ```json ... ``` 或 ``` ... ``` 代码块
    for pattern in [r"```json\s*([\s\S]*?)\s*```", r"```\s*([\s\S]*?)\s*```"]:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            parsed = _try_load(match.group(1).strip())
            if parsed is not None:
                return parsed

    # 中文省略号替换
    normalized = text.replace("…", "...")
    if normalized != text:
        parsed = _try_load(normalized)
        if parsed is not None:
            return parsed
        text = normalized

    # 从最外层花括号截取
    start_idx = text.find('{')
    if start_idx != -1:
        brace_count = 0
        for i in range(start_idx, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    candidate = text[start_idx:i+1]
                    parsed = _try_load(candidate)
                    if parsed is not None:
                        return parsed

    return None


def parse_json_response(response_str: str, is_guided_decoding: bool = True) -> dict:
    """
    解析 JSON 响应，支持 guided decoding 和普通模式

    Args:
        response_str: 模型返回的响应字符串
        is_guided_decoding: 是否启用了 guided decoding（默认 True）

    Returns:
        解析后的 JSON 对象

    说明：
        - 当启用 guided decoding 时，模型输出应该是纯 JSON 格式
        - 当禁用 guided decoding 时，可能包含 markdown code block 或其他文本
    """
    parsed = _load_json_from_text(response_str)
    if parsed is None:
        logging.error(f"无法在响应中找到有效的 JSON")
        logging.error(f"原始响应: {str(response_str)[:200]}...")
        raise ValueError(f"无法解析 JSON 响应，响应格式不正确")
    return parsed


def convert_qwen3_coordinates_to_absolute(bbox_or_coords, img_width, img_height, is_bbox=True):
    """
    将 Qwen3 模型返回的相对坐标（0-1000范围）转换为绝对坐标

    Args:
        bbox_or_coords: 相对坐标或边界框，范围为 0-1000
        img_width: 图像宽度
        img_height: 图像高度
        is_bbox: 是否为边界框（True）或坐标点（False）

    Returns:
        转换后的绝对坐标或边界框
    """
    if is_bbox:
        # bbox: [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox_or_coords
        x1 = int(x1 / 1000 * img_width)
        x2 = int(x2 / 1000 * img_width)
        y1 = int(y1 / 1000 * img_height)
        y2 = int(y2 / 1000 * img_height)
        return [x1, y1, x2, y2]
    else:
        # coordinates: [x, y]
        x, y = bbox_or_coords
        x = int(x / 1000 * img_width)
        y = int(y / 1000 * img_height)
        return [x, y]


def validate_action_parameters(decider_response):
    """
    校验不同动作的字段完整性

    Args:
        decider_response: 解析后的 JSON 响应字典

    Raises:
        ValueError: 当必需字段缺失时
    """
    action = decider_response.get("action")
    parameters = decider_response.get("parameters", {})

    if not action:
        raise ValueError("Missing required field: 'action'")

    if not decider_response.get("reasoning"):
        raise ValueError("Missing required field: 'reasoning'")

    # 根据不同动作类型校验必需参数
    if action == "click":
        if not parameters.get("target_element"):
            raise ValueError("Click action missing required parameter: 'target_element'")
        # e2e模式下需要校验bbox
        # 注意：这里不直接检查bbox，因为可能在非e2e模式下不需要
    elif action == "click_input":
        if not parameters.get("target_element"):
            raise ValueError("Click_input action missing required parameter: 'target_element'")
        if not parameters.get("bbox"):
            raise ValueError("Click_input action missing required parameter: 'bbox'")
        if not parameters.get("text"):
            raise ValueError("Click_input action missing required parameter: 'text'")

    elif action == "input":
        if "text" not in parameters:
            raise ValueError("Input action missing required parameter: 'text'")
        # text可以为空字符串，所以只检查是否存在该字段

    elif action == "swipe":
        direction = parameters.get("direction")
        if not direction:
            raise ValueError("Swipe action missing required parameter: 'direction'")
        if direction.upper() not in ["UP", "DOWN", "LEFT", "RIGHT"]:
            raise ValueError(f"Invalid swipe direction: '{direction}'. Must be one of: UP, DOWN, LEFT, RIGHT")

    elif action == "done":
        status = parameters.get("status")
        if not status:
            raise ValueError("Done action missing required parameter: 'status'")

    elif action == "long_press":
        if not parameters.get("target_element"):
            raise ValueError("Long_press action missing required parameter: 'target_element'")

    elif action == "open_app":
        if not parameters.get("app_name"):
            raise ValueError("Open_app action missing required parameter: 'app_name'")

    elif action == "press_home":
        # press_home动作不需要额外参数
        pass

    elif action == "press_back":
        # press_back动作不需要额外参数
        pass

    elif action == "wait":
        # wait动作通常不需要额外参数
        pass

    else:
        raise ValueError(f"Unknown action: '{action}'")

    return True


def robust_json_loads(s):
    """健壮解析 response_str，使用统一解析逻辑。"""
    parsed = _load_json_from_text(s)
    if parsed is None:
        logging.error(f"解析 response_str 失败")
        logging.error(f"原始内容: {str(s)[:300]}...")
        raise ValueError(f"无法解析 JSON 响应: 响应格式不正确")
    return parsed


def validate_decider_response(response_dict, use_e2e=False):
    """
    校验 Decider 模型响应，包括基础参数校验和e2e模式特殊校验

    Args:
        response_dict: 解析后的JSON响应对象
        use_e2e: 是否使用e2e模式

    Raises:
        ValueError: 校验失败时抛出异常
    """
    # 基础参数校验
    validate_action_parameters(response_dict)

    # e2e模式的特殊校验
    if use_e2e:
        action_name = response_dict["action"]
        parameters = response_dict["parameters"]

        if action_name == "click":
            # e2e模式下click动作需要bbox
            if "bbox" not in parameters or parameters["bbox"] is None:
                raise ValueError("E2E mode: click action missing required parameter: 'bbox'")

        elif action_name == "swipe":
            # e2e模式下swipe动作可能需要起始和结束坐标
            if "start_coords" in parameters and "end_coords" in parameters:
                if parameters["start_coords"] is None or parameters["end_coords"] is None:
                    logging.warning("E2E mode: swipe action has null start_coords or end_coords, will fall back to direction-based swipe")


def validate_grounder_response(response_dict):
    """
    校验 Grounder 模型响应

    Args:
        response_dict: 解析后的JSON响应对象

    Raises:
        ValueError: 校验失败时抛出异常
    """
    # Grounder需要至少返回coordinates或bbox
    if "coordinates" not in response_dict and not any(
        key.lower() in ["bbox", "bbox_2d", "bbox-2d", "bbox_2D", "bbox2d"]
        for key in response_dict.keys()
    ):
        raise ValueError("Grounder response must contain 'coordinates' or 'bbox' field")


def compute_swipe_positions(direction, img_width, img_height):
    direction = direction.upper()
    if direction == "DOWN":
        return (
            0.5 * img_width,
            SWIPE_V_START * img_height,
            0.5 * img_width,
            SWIPE_V_END * img_height,
        )
    if direction == "UP":
        return (
            0.5 * img_width,
            SWIPE_V_END * img_height,
            0.5 * img_width,
            SWIPE_V_START * img_height,
        )
    if direction == "LEFT":
        return (
            SWIPE_H_END * img_width,
            0.5 * img_height,
            SWIPE_H_START * img_width,
            0.5 * img_height,
        )
    if direction == "RIGHT":
        return (
            SWIPE_H_START * img_width,
            0.5 * img_height,
            SWIPE_H_END * img_width,
            0.5 * img_height,
        )
    raise ValueError(f"Unknown swipe direction: {direction}")
