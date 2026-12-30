from openai import OpenAI
import base64
from PIL import Image
import json
import io
import logging
import time
import re
import os
import argparse
import textwrap
import cv2
import sys
from PIL import Image, ImageDraw, ImageFont


from pathlib import Path
from utils.mobile_device import (
    _load_app_config,
    Device,
    AndroidDevice,
    HarmonyDevice,
    call_model_with_validation_retry,
    _load_json_from_text,
    parse_json_response,
    convert_qwen3_coordinates_to_absolute,
    validate_action_parameters,
    robust_json_loads,
    validate_decider_response,
    validate_grounder_response,
    compute_swipe_positions,
)
from utils.load_md_prompt import load_prompt
from dotenv import load_dotenv
from .user_preference_extractor import (
    PreferenceExtractor, 
    retrieve_user_preferences, 
    should_extract_preferences,
    combine_context
)
 
# 清除可能已存在的 handlers，避免重复配置
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout,
    force=True  # Python 3.8+ 支持 force=True，强制重置
)
# >>>>>>>>>> logging 配置结束 <<<<<<<<<<



# 截图缩放比例
factor = 0.5



# ============ 常数定义 ============
MAX_STEPS = 15
MAX_RETRIES = 5
TEMP_INCREMENT = 0.1
INITIAL_TEMP = 0.0
API_TIMEOUT = 30
DECIDER_MAX_TOKENS = 256
GROUNDER_MAX_TOKENS = 128
DEVICE_WAIT_TIME = 0.5
APP_STOP_WAIT = 3

# 滑动坐标缩放比例
SWIPE_V_START = 0.3
SWIPE_V_END = 0.7
SWIPE_H_START = 0.3
SWIPE_H_END = 0.7




decider_client = None
grounder_client = None
planner_client = None

planner_model = ""
decider_model = ""
grounder_model = ""


# 全局偏好提取器
preference_extractor = None
def init(service_ip, decider_port, grounder_port, planner_port, enable_user_profile=False, use_graphrag=False):
    global decider_client, grounder_client, planner_client, general_client, general_model, apps, preference_extractor
    
    # 加载环境变量
    env_path = Path(__file__).parent / ".env"
    load_dotenv(env_path)
    decider_client = OpenAI(
        api_key = "0",
        base_url = f"http://{service_ip}:{decider_port}/v1",
    )
    grounder_client = OpenAI(
        api_key = "0",
        base_url = f"http://{service_ip}:{grounder_port}/v1",
    )
    planner_client = OpenAI(
        api_key = "0",
        base_url = f"http://{service_ip}:{planner_port}/v1",
    )
    
    # 初始化偏好提取器（可由命令行开关控制）
    if enable_user_profile:
        preference_extractor = PreferenceExtractor(planner_client, planner_model, use_graphrag=use_graphrag)
    else:
        preference_extractor = None
    

# ============ 工具函数 ============






def get_screenshot(device, device_type="Android"):
    """
    获取设备截图并编码为base64
    
    Args:
        device: 设备对象
        device_type: 设备类型，"Android" 或 "Harmony"
        
    Returns:
        Base64编码的截图字符串
    """
    # 根据设备类型使用不同的截图路径，避免冲突
    if device_type == "Android":
        screenshot_path = "screenshot-Android.jpg"
    else:
        screenshot_path = "screenshot-Harmony.jpg"
    
    device.screenshot(screenshot_path)
    # resize the screenshot to reduce the size for processing
    img = Image.open(screenshot_path)
    img = img.resize((int(img.width * factor), int(img.height * factor)), Image.Resampling.LANCZOS)
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    screenshot = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return screenshot


def create_swipe_visualization(data_dir, image_index, direction, start_x=None, start_y=None, end_x=None, end_y=None):
    """为滑动动作创建可视化图像"""
    try:
        # 读取原始截图
        img_path = os.path.join(data_dir, f"{image_index}.jpg")
        if not os.path.exists(img_path):
            return
            
        img = cv2.imread(img_path)
        if img is None:
            return
            
        height, width = img.shape[:2]
        
        # 如果提供了具体坐标，使用具体坐标；否则根据方向计算
        if start_x is not None and start_y is not None and end_x is not None and end_y is not None:
            start_point = (int(start_x), int(start_y))
            end_point = (int(end_x), int(end_y))
        else:
            # 根据方向计算箭头起点和终点
            center_x, center_y = width // 2, height // 2
            arrow_length = min(width, height) // 4
            
            if direction == "up":
                start_point = (center_x, center_y + arrow_length // 2)
                end_point = (center_x, center_y - arrow_length // 2)
            elif direction == "down":
                start_point = (center_x, center_y - arrow_length // 2)
                end_point = (center_x, center_y + arrow_length // 2)
            elif direction == "left":
                start_point = (center_x + arrow_length // 2, center_y)
                end_point = (center_x - arrow_length // 2, center_y)
            elif direction == "right":
                start_point = (center_x - arrow_length // 2, center_y)
                end_point = (center_x + arrow_length // 2, center_y)
            else:
                return
            
        # 绘制箭头
        cv2.arrowedLine(img, start_point, end_point, (255, 0, 0), 8, tipLength=0.3)  # 蓝色箭头
        
        # 添加文字说明
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = f"SWIPE {direction.upper()}"
        text_size = cv2.getTextSize(text, font, 1.5, 3)[0]
        text_x = (width - text_size[0]) // 2
        text_y = 50
        cv2.putText(img, text, (text_x, text_y), font, 1.5, (255, 0, 0), 3)  # 蓝色文字
        
        # 保存可视化图像
        swipe_path = os.path.join(data_dir, f"{image_index}_swipe.jpg")
        cv2.imwrite(swipe_path, img)
        
    except Exception as e:
        logging.warning(f"Failed to create swipe visualization: {e}")

# 预处理 response_str，增强健壮性


def get_device_paths(device_type, image_index=None):
    """
    获取设备相关的文件路径
    
    Args:
        device_type: 设备类型 ("Android" 或 "Harmony")
        image_index: 图像索引（可选）
    
    Returns:
        dict: 包含 img_path, screenshot_name, current_dir 的字典
    """
    current_dir = os.getcwd()
    screenshot_name = "screenshot-Android.jpg" if device_type == "Android" else "screenshot-Harmony.jpg"
    img_path = os.path.join(current_dir, screenshot_name)
    return {
        "img_path": img_path,
        "screenshot_name": screenshot_name,
        "current_dir": current_dir
    }







def build_decider_messages(task, history, screenshot, e2e):
    from prompts.decider_qwen3_e2e import DECIDER_SYSTEM_PROMPT, DECIDER_USER_PROMPT, DECIDER_CURRENT_STEP_PROMPT
    
    # 1. 处理历史记录字符串
    if len(history) == 0:
        history_str = "(No history)"
    else:
        history_str = "\n".join(f"{idx}. {h}" for idx, h in enumerate(history, 1))

    # 2. 准备前半部分文本（对应训练数据中 <image> 之前的内容）
    # 包含：Task, History, Constraints
    context_text = DECIDER_USER_PROMPT.format(task=task, history=history_str)
    
    # 3. 准备后半部分文本（对应训练数据中 <image> 之后的内容）
    # 包含：Instruction (Please provide the next action...)
    instruction_text = DECIDER_CURRENT_STEP_PROMPT

    # 4. 构建单一的 User Message
    # 结构严格遵循：[前半段文本] -> [图片] -> [后半段指令]
    # 这样模型看到的输入序列就是：Text(Context) + ImageToken + Text(Instruction)
    messages = [
        {
            "role": "system",
            "content": DECIDER_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": context_text  # 对应 <image> 上方的文本
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{screenshot}"
                    }
                },
                {
                    "type": "text",
                    "text": instruction_text  # 对应 <image> 下方的文本
                }
            ]
        }
    ]
    
    # 打印用于调试（实际生产建议去掉）
    print(json.dumps(messages, ensure_ascii=False, indent=2)[:1000] + "...")
    
    return messages


def append_action_and_history(actions, history, decider_response, action_record):
    """统一记录动作和历史，减少重复代码。"""
    actions.append(action_record)
    history.append(json.dumps(decider_response, ensure_ascii=False))


def handle_click_input_action(decider_response, device, img, image_index, actions, history):
    text = decider_response["parameters"]["text"]
    bbox = decider_response["parameters"]["bbox"]
    bbox = convert_qwen3_coordinates_to_absolute(bbox, img.width, img.height, is_bbox=True)
    x1, y1, x2, y2 = bbox
    position_x = (x1 + x2) // 2
    position_y = (y1 + y2) // 2

    device.click(position_x, position_y)
    device.input(text)
    append_action_and_history(actions, history, decider_response, {
        "type": "click_input",
        "position_x": position_x,
        "position_y": position_y,
        "bounds": [x1, y1, x2, y2],
        "text": f"{text}",
        "action_index": image_index
    })


def handle_input_action(decider_response, device, image_index, actions, history):
    text = decider_response["parameters"]["text"]
    device.input(text)
    append_action_and_history(actions, history, decider_response, {
        "type": "input",
        "text": text,
        "action_index": image_index
    })


def handle_open_app_action(decider_response, device, image_index, actions, history):
    app_name = decider_response["parameters"]["app_name"]
    try:
        device.start_app(app_name)
    except Exception as e:
        logging.warning(f"Open app by app_name failed: {e}, trying as package name")
        device.app_start(app_name)

    append_action_and_history(actions, history, decider_response, {
        "type": "open_app",
        "app_name": app_name,
        "action_index": image_index
    })


def handle_press_home_action(decider_response, device, device_type, image_index, actions, history):
    if device_type == "Android":
        device.keyevent("home")
    else:
        from hmdriver2.proto import KeyCode

        if hasattr(KeyCode, "HOME"):
            device.keyevent(KeyCode.HOME)
        else:
            device.keyevent(1)

    append_action_and_history(actions, history, decider_response, {
        "type": "press_home",
        "action_index": image_index
    })


def handle_press_back_action(decider_response, device, device_type, image_index, actions, history):
    if device_type == "Android":
        device.keyevent("back")
    else:
        from hmdriver2.proto import KeyCode

        if hasattr(KeyCode, "BACK"):
            device.keyevent(KeyCode.BACK)
        else:
            device.keyevent(2)

    append_action_and_history(actions, history, decider_response, {
        "type": "press_back",
        "action_index": image_index
    })


def handle_wait_action(decider_response, image_index, actions, history):
    print("Waiting for a while...")
    append_action_and_history(actions, history, decider_response, {
        "type": "wait",
        "action_index": image_index
    })
    time.sleep(DEVICE_WAIT_TIME * 2)


def save_hierarchy(device, device_type, data_dir, image_index):
    """根据设备类型保存 UI hierarchy。Android 保存为 XML，Harmony 保存为 JSON。"""
    if device_type == "Android":
        logging.info("Dumping UI hierarchy...")
        try:
            hierarchy = device.dump_hierarchy()
        except Exception as e:
            logging.error(f"Failed to dump UI hierarchy: {e}")
            hierarchy = "<hierarchy_dump_failed/>"

        hierarchy_path = os.path.join(data_dir, f"{image_index}.xml")
        with open(hierarchy_path, "w", encoding="utf-8") as f:
            f.write(hierarchy)
        return

    try:
        hierarchy = device.dump_hierarchy()
    except Exception as e:
        logging.error(f"Failed to dump UI hierarchy: {e}")
        hierarchy = {}

    hierarchy_path = os.path.join(data_dir, f"{image_index}.json")
    try:
        if isinstance(hierarchy, str):
            hierarchy_json = json.loads(hierarchy)
        else:
            hierarchy_json = hierarchy
        with open(hierarchy_path, "w", encoding="utf-8") as f:
            json.dump(hierarchy_json, f, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        logging.warning(f"Failed to parse hierarchy as JSON, saving as plain text")
        with open(hierarchy_path, "w", encoding="utf-8") as f:
            f.write(str(hierarchy))


def handle_click_action(decider_response, device, img, screenshot_resize, grounder_prompt_template_bbox,
                        grounder_prompt_template_no_bbox, bbox_flag, use_qwen3, use_e2e,
                        data_dir, device_paths, current_image, image_index, actions, history):
    reasoning = decider_response["reasoning"]
    target_element = decider_response["parameters"]["target_element"]

    if use_e2e:
        bbox = decider_response["parameters"]["bbox"]
        if bbox is None:
            logging.error("E2E mode: bbox not found in decider response")
            raise ValueError("E2E mode requires bbox in decider response")

        logging.info(f"E2E mode: Using bbox directly from decider: {bbox}")
        if use_qwen3:
            bbox = convert_qwen3_coordinates_to_absolute(bbox, img.width, img.height, is_bbox=True)
        x1, y1, x2, y2 = bbox
    else:
        grounder_prompt = (grounder_prompt_template_bbox if bbox_flag else grounder_prompt_template_no_bbox).format(
            reasoning=reasoning, description=target_element
        )

        try:
            grounder_response = call_model_with_validation_retry(
                grounder_client,
                grounder_model,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{screenshot_resize}"}},
                            {"type": "text", "text": grounder_prompt},
                        ]
                    }
                ],
                validator_func=validate_grounder_response,
                max_retries=MAX_RETRIES,
                max_tokens=GROUNDER_MAX_TOKENS,
                context="Grounder"
            )
        except Exception as e:
            logging.error(f"Grounder 处理失败: {e}")
            raise

        if bbox_flag:
            bbox = None
            for key in grounder_response:
                if key.lower() in ["bbox", "bbox_2d", "bbox-2d", "bbox_2D", "bbox2d"]:
                    bbox = grounder_response[key]
                    break

            if bbox is None:
                raise ValueError("Grounder response validation failed: no bbox field found")

            if use_qwen3:
                bbox = convert_qwen3_coordinates_to_absolute(bbox, img.width, img.height, is_bbox=True)
                x1, y1, x2, y2 = bbox
            else:
                x1, y1, x2, y2 = [int(coord / factor) for coord in bbox]
        else:
            coordinates = grounder_response["coordinates"]
            if use_qwen3:
                coordinates = convert_qwen3_coordinates_to_absolute(coordinates, img.width, img.height, is_bbox=False)
                x, y = coordinates
            else:
                x, y = [int(coord / factor) for coord in coordinates]

    if bbox_flag or use_e2e:
        print(f"Clicking on bbox: [{x1}, {y1}, {x2}, {y2}]")
        print(f"Image size: width={img.width}, height={img.height}")
        print(f"Adjusted bbox: [{x1}, {y1}, {x2}, {y2}]")
        position_x = (x1 + x2) // 2
        position_y = (y1 + y2) // 2
        device.click(position_x, position_y)
        append_action_and_history(actions, history, decider_response, {
            "type": "click",
            "position_x": position_x,
            "position_y": position_y,
            "bounds": [x1, y1, x2, y2],
            "action_index": image_index
        })

        img_path = os.path.join(device_paths["current_dir"], current_image)
        save_path = os.path.join(data_dir, f"{image_index}_highlighted.jpg")
        img = Image.open(img_path)
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype("msyh.ttf", 40)
        text = f"CLICK [{position_x}, {position_y}]"
        text = textwrap.fill(text, width=20)
        text_width, text_height = draw.textbbox((0, 0), text, font=font)[2:]
        draw.text((img.width / 2 - text_width / 2, 0), text, fill="red", font=font)
        img.save(save_path)

        bounds_path = os.path.join(data_dir, f"{image_index}_bounds.jpg")
        img_bounds = Image.open(save_path)
        draw_bounds = ImageDraw.Draw(img_bounds)
        draw_bounds.rectangle([x1, y1, x2, y2], outline='red', width=5)
        img_bounds.save(bounds_path)

        # 绘制点击位置
        cv2image = cv2.imread(bounds_path)
        if cv2image is not None:
            cv2.circle(cv2image, (position_x, position_y), 15, (0, 255, 0), -1)
            click_point_path = os.path.join(data_dir, f"{image_index}_click_point.jpg")
            cv2.imwrite(click_point_path, cv2image)
    else:
        device.click(x, y)
        append_action_and_history(actions, history, decider_response, {
            "type": "click",
            "position_x": x,
            "position_y": y,
            "action_index": image_index
        })


def handle_swipe_action(decider_response, device, img, use_e2e, use_qwen3, data_dir, image_index, actions, history):
    direction = decider_response["parameters"]["direction"].upper()

    if use_e2e:
        start_coords = decider_response["parameters"].get("start_coords")
        end_coords = decider_response["parameters"].get("end_coords")

        if start_coords and end_coords:
            if use_qwen3:
                start_coords = convert_qwen3_coordinates_to_absolute(start_coords, img.width, img.height, is_bbox=False)
                end_coords = convert_qwen3_coordinates_to_absolute(end_coords, img.width, img.height, is_bbox=False)

            start_x, start_y = start_coords
            end_x, end_y = end_coords

            logging.info(f"E2E mode: swipe from [{start_x}, {start_y}] to [{end_x}, {end_y}]")
            device.swipe_with_coords(start_x, start_y, end_x, end_y)

            append_action_and_history(actions, history, decider_response, {
                "type": "swipe",
                "press_position_x": start_x,
                "press_position_y": start_y,
                "release_position_x": end_x,
                "release_position_y": end_y,
                "direction": direction.lower(),
                "action_index": image_index
            })
            create_swipe_visualization(data_dir, image_index, direction.lower(), start_x, start_y, end_x, end_y)
        else:
            logging.warning("E2E mode: start_coords or end_coords not found, falling back to direction-based swipe")
            press_position_x, press_position_y, release_position_x, release_position_y = compute_swipe_positions(direction, img.width, img.height)
            device.swipe_with_coords(press_position_x, press_position_y, release_position_x, release_position_y,)
            append_action_and_history(actions, history, decider_response, {
                "type": "swipe",
                "press_position_x": press_position_x,
                "press_position_y": press_position_y,
                "release_position_x": release_position_x,
                "release_position_y": release_position_y,
                "direction": direction.lower(),
                "action_index": image_index
            })
            create_swipe_visualization(data_dir, image_index, direction.lower())
    else:
        press_position_x, press_position_y, release_position_x, release_position_y = compute_swipe_positions(direction, img.width, img.height)
        device.swipe_with_coords(press_position_x, press_position_y, release_position_x, release_position_y,)
        append_action_and_history(actions, history, decider_response, {
            "type": "swipe",
            "press_position_x": press_position_x,
            "press_position_y": press_position_y,
            "release_position_x": release_position_x,
            "release_position_y": release_position_y,
            "direction": direction.lower(),
            "action_index": image_index
        })
        create_swipe_visualization(data_dir, image_index, direction.lower())

def task_in_app(app, old_task, task, device, data_dir, bbox_flag=True, use_qwen3=True, device_type="Android", use_e2e=False):
    history = []
    actions = []
    reacts = []
    grounder_prompt_template_bbox = None
    grounder_prompt_template_no_bbox = None

    if use_e2e:
        # 在e2e模式下使用e2e流程
        logging.info("Using e2e mode with e2e_qwen3.md")

    elif use_qwen3:
        grounder_prompt_template_bbox = load_prompt("grounder_qwen3_bbox.md")
        grounder_prompt_template_no_bbox = load_prompt("grounder_qwen3_coordinates.md")

    else:
        grounder_prompt_template_bbox = load_prompt("grounder_bbox.md")
        grounder_prompt_template_no_bbox = load_prompt("grounder_coordinates.md")
    while True:     
        if len(actions) >= MAX_STEPS:
            logging.info("Reached maximum steps, stopping the task.")
            break

        screenshot_resize = get_screenshot(device, device_type)

        
        messages = build_decider_messages(task, history, screenshot_resize, use_e2e)
        logging.info(f"Decider messages[200]: \n{messages[200:]}")

        # --- 调用 Decider 模型 ---
        try:
            # 为e2e模式创建特定的校验器
            def decider_validator(response):
                validate_decider_response(response, use_e2e=use_e2e)
            
            decider_response = call_model_with_validation_retry(
                decider_client,
                decider_model,
                messages,
                validator_func=decider_validator,
                max_retries=MAX_RETRIES,
                max_tokens=DECIDER_MAX_TOKENS,
                context="Decider"
            )

            converted_item = {
                "reasoning": decider_response["reasoning"],
                "function": {
                    "name": decider_response["action"],
                    "parameters": decider_response["parameters"]
                }
            }
        except Exception as e:
            logging.error(f"Decider 处理失败: {e}")
            raise

        
        reacts.append(converted_item)
        action = decider_response["action"]

        # compute image index for this loop iteration (1-based)
        image_index = len(actions) + 1
        device_paths = get_device_paths(device_type)
        img_path = device_paths["img_path"]
        current_image = device_paths["screenshot_name"]
        
        save_path = os.path.join(data_dir, f"{image_index}.jpg")
        img = Image.open(img_path)
        img.save(save_path)

        # attach index to the most recent react (reasoning)
        if reacts:
            try:
                reacts[-1]["action_index"] = image_index
            except Exception:
                pass

        # 根据设备类型保存hierarchy
        save_hierarchy(device, device_type, data_dir, image_index)
        
        if action == "done":
            print("Task completed.")
            status = decider_response["parameters"]["status"]
            actions.append({
                "type": "done",
                "status": status,
                "action_index": image_index
            })
            break

        action_handlers = {
            "click": lambda: handle_click_action(
                decider_response, device, img, screenshot_resize,
                grounder_prompt_template_bbox, grounder_prompt_template_no_bbox,
                bbox_flag, use_qwen3, use_e2e,
                data_dir, device_paths, current_image, image_index, actions, history
            ),
            "swipe": lambda: handle_swipe_action(
                decider_response, device, img, use_e2e, use_qwen3,
                data_dir, image_index, actions, history
            ),
            "click_input": lambda: handle_click_input_action(decider_response, device, img, image_index, actions, history),
            "input": lambda: handle_input_action(decider_response, device, image_index, actions, history),
            "open_app": lambda: handle_open_app_action(decider_response, device, image_index, actions, history),
            "press_home": lambda: handle_press_home_action(decider_response, device, device_type, image_index, actions, history),
            "press_back": lambda: handle_press_back_action(decider_response, device, device_type, image_index, actions, history),
            "wait": lambda: handle_wait_action(decider_response, image_index, actions, history),
        }

        handler = action_handlers.get(action)
        if handler is None:
            raise ValueError(f"Unknown action: {action}")
        handler()
        
    
    from datetime import datetime
    
    # 获取当前日期、星期和时间
    now = datetime.now()
    weekdays = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']
    execution_timestamp = {
        "date": now.strftime("%Y-%m-%d"),
        "weekday": weekdays[now.weekday()],
        "time": now.strftime("%H:%M:%S")
    }
    
    data = {
        "app_name": app,
        "task_type": None,
        "old_task_description": old_task,
        "task_description": task,
        "execution_timestamp": execution_timestamp,
        "action_count": len(actions),
        "actions": actions
    }

    with open(os.path.join(data_dir, "actions.json"), "w", encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    with open(os.path.join(data_dir, "react.json"), "w", encoding='utf-8') as f:
        json.dump(reacts, f, ensure_ascii=False, indent=4)
    
    # 任务完成后，异步提取用户偏好
    if preference_extractor and should_extract_preferences(data):
        task_data = {
            'task_description': task,
            'actions': actions,
            'reacts': reacts,
            'app_name': app
        }
        preference_extractor.extract_async(task_data)
        logging.info("Submitted preference extraction task")


def parse_planner_response(response_str: str):
    """
    解析 Planner 模型响应，使用统一的 JSON 解析逻辑
    
    Args:
        response_str: 模型返回的响应字符串
    
    Returns:
        解析后的 JSON 对象，或 None 如果解析失败
    """
    parsed = _load_json_from_text(response_str)
    if parsed is None:
        logging.error(f"解析 Planner 响应失败")
        logging.error(f"原始内容: {str(response_str)[:300]}...")
    return parsed

def get_app_package_name(task_description, use_graphrag=False, device_type="Android", use_experience=False):
    """单阶段：本地检索经验，调用模型完成应用选择和任务描述生成。"""
    current_file_path = Path(__file__).resolve()
    current_dir = current_file_path.parent
    default_template_path = current_dir.parent.parent / "utils" /"experience" / "templates-new.json"
    logging.debug("Using template path: %s", default_template_path)

    # 本地检索经验
    experience_content = ""
    if use_experience:
        from utils.local_experience import PromptTemplateSearch

        search_engine = PromptTemplateSearch(default_template_path)
        experience_content = search_engine.get_experience(task_description, 1)
        logging.debug("检索到的相关经验:\n%s", experience_content)
    else:
        logging.debug("经验检索已禁用")
        
    if device_type == "Android":
        planner_prompt_template = load_prompt("planner_oneshot.md")
    elif device_type == "Harmony":
        planner_prompt_template = load_prompt("planner_oneshot_harmony.md")
    
    # 检索用户偏好
    user_preferences = {}
    if preference_extractor and preference_extractor.mem:
        user_preferences = retrieve_user_preferences(
            task_description,
            preference_extractor.mem,
            use_graphrag=use_graphrag
        )
        if user_preferences:
            print(f"检索到的用户偏好 (使用{'GraphRAG' if use_graphrag else '向量检索'}):\n{user_preferences}")
        else:
            print("未找到相关用户偏好")
    # 结合上下文
    enhanced_context = combine_context(experience_content, user_preferences)
    # 构建Prompt
    prompt = planner_prompt_template.format(
        task_description=task_description,
        experience_content=enhanced_context
    )
    response_str = planner_client.chat.completions.create(
        model = planner_model,
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ],
    ).choices[0].message.content
    logging.info(f"Planner 响应: \n{response_str}")
    response_json = parse_planner_response(response_str)
    if response_json is None:
        logging.error("无法解析模型响应为 JSON。")
        logging.error(f"原始响应内容: {response_str}")
        raise ValueError("无法解析模型响应为 JSON。")
    app_name = response_json.get("app_name")
    package_name = response_json.get("package_name")
    final_desc = response_json.get("final_task_description", task_description)
    return app_name, package_name, final_desc


def execute_single_task(task_description, device, data_dir, use_experience, use_graphrag, current_device_type, use_qwen3_model, use_e2e=False):
    """
    执行单个任务的通用函数
    
    Args:
        task_description: 任务描述
        device: 设备对象
        data_dir: 数据保存目录
        use_experience: 是否使用经验改写任务
        use_graphrag: 是否使用GraphRAG
        current_device_type: 设备类型
        use_qwen3_model: 是否使用Qwen3模型
        use_e2e: 是否使用e2e模式（skip grounder调用）
    """
    # 调用 planner 获取应用名称和包名
    logging.info(f"Calling planner to get app_name and package_name")
    app_name, package_name, planner_task_description = get_app_package_name(
        task_description, use_graphrag=use_graphrag, device_type=current_device_type, use_experience=use_experience
    )

    # 根据 use_experience 参数决定是否使用 planner 改写的任务描述
    if use_experience:
        logging.info(f"Using experience: using planner-rewritten task description")
        new_task_description = planner_task_description
        logging.info(f"New task description: {new_task_description}")
    else:
        logging.info(f"Not using experience: using original task description")
        new_task_description = task_description

    logging.info(f"Starting task in app: {app_name} (package: {package_name})")
    device.app_start(package_name)
    task_in_app(app_name, task_description, new_task_description, device, data_dir, True, use_qwen3_model, current_device_type, use_e2e)
    time.sleep(APP_STOP_WAIT)  # 等待后再停止应用
    logging.info(f"Stopping app: {app_name} (package: {package_name})")
    device.app_stop(package_name)


# for testing purposes
if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="MobiMind Agent")
    parser.add_argument("--service_ip", type=str, default="localhost", help="Ip for the services (default: localhost)")
    parser.add_argument("--decider_port", type=int, default=8000, help="Port for decider service (default: 8000)")
    parser.add_argument("--grounder_port", type=int, default=8001, help="Port for grounder service (default: 8001)")
    parser.add_argument("--planner_port", type=int, default=8002, help="Port for planner service (default: 8002)")
    parser.add_argument("--user_profile", choices=["on", "off"], default="off", help="Enable user profile memory (default: off)")
    parser.add_argument("--use_graphrag", choices=["on", "off"], default="off", help="Use GraphRAG for user profile preference memory (default: off)")
    parser.add_argument("--clear_memory", action="store_true", help="Force clear all stored user memories and exit")
    parser.add_argument("--device", type=str, default="Android", choices=["Android", "Harmony"], help="Device type: Android or Harmony (default: Android)")
    parser.add_argument("--use_qwen3", choices=["on", "off"], default="on", help="Whether to use Qwen3VL-based model (default: on)")
    parser.add_argument("--use_experience", choices=["on", "off"], default="off", help="Whether to use experience (use planner for task rewriting) (default: off)")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory to save data (default: ./data relative to script location)")
    parser.add_argument("--task_file", type=str, default=None, help="Path to task.json file (default: ./task.json relative to script location)")
    parser.add_argument("--e2e", action="store_true", default=True, help="Enable e2e mode: use e2e_qwen3.md as decider prompt and return coordinates directly from decider (default: True)")
    args = parser.parse_args()

    # 使用命令行参数初始化
    enable_user_profile = (args.user_profile == "on")
    use_graphrag = (args.use_graphrag == "on")
    init(args.service_ip, args.decider_port, args.grounder_port, args.planner_port,
        enable_user_profile=enable_user_profile, use_graphrag=use_graphrag)

    # 如果需要清除记忆，优先执行并退出
    if args.clear_memory:
        if enable_user_profile and preference_extractor and getattr(preference_extractor, 'mem', None):
            try:
                count = preference_extractor.clear_all_memories()
                print(f"Memory cleared. Deleted {count} item(s).")
            except Exception as e:
                print(f"Failed to clear memory: {e}")
        else:
            print("User profile is disabled or memory client not initialized; nothing to clear.")
        raise SystemExit(0)
    # 根据 --device 参数选择设备类型
    if args.device == "Android":
        device = AndroidDevice()
        logging.info("Using AndroidDevice")
    elif args.device == "Harmony":
        device = HarmonyDevice()
        logging.info("Using HarmonyDevice")
    else:
        raise ValueError(f"Unknown device type: {args.device}")
    
    logging.info(f"Connected to device: {args.device}")
    use_qwen3_model = (args.use_qwen3 == "on")
    use_experience = (args.use_experience == "on")
    current_device_type = args.device  # 保存设备类型用于后续使用
    logging.info(f"Use Qwen3 model: {use_qwen3_model}")
    logging.info(f"Use experience (planner task rewriting): {use_experience}")
    logging.info(f"Device type: {current_device_type}")
    logging.info(f"Use E2E mode: {args.e2e}")
    # 配置数据保存目录
    if args.data_dir:
        data_base_dir = args.data_dir
        logging.info(f"Using custom data directory: {data_base_dir}")
    else:
        data_base_dir = os.path.join(os.path.dirname(__file__), 'data')
        logging.info(f"Using default data directory: {data_base_dir}")
    
    if not os.path.exists(data_base_dir):
        os.makedirs(data_base_dir)
        logging.info(f"Created data directory: {data_base_dir}")

    # 读取任务列表
    if args.task_file:
        task_json_path = args.task_file
        logging.info(f"Using custom task file: {task_json_path}")
    else:
        task_json_path = os.path.join(os.path.dirname(__file__), "task.json")
    with open(task_json_path, "r", encoding="utf-8") as f:
        task_list = json.load(f)
    
    # print(task_list)

    for task_item in task_list:
        # 支持两种格式：
        # 1. 简单字符串格式: ["task1", "task2", ...]
        # 2. 结构化格式: {"app": "app_name", "type": "type_name", "tasks": ["task1", "task2", ...]}
        
        if isinstance(task_item, dict):
            # 新格式：结构化任务
            app_name_from_file = task_item.get("app")
            task_type = task_item.get("type", "default")
            tasks_list = task_item.get("tasks", [])
            
            
            # 遍历该应用和类型下的所有任务
            for task_index, task_description in enumerate(tasks_list, 1):
                # 创建 data_dir: data_base_dir/app/type/task_index
                data_dir = os.path.join(data_base_dir, app_name_from_file, task_type, str(task_index))
                os.makedirs(data_dir, exist_ok=True)
                logging.info(f"Processing task {task_index} of {app_name_from_file}/{task_type}: {task_description}")

                
                execute_single_task(task_description, device, data_dir, use_experience, use_graphrag, current_device_type, use_qwen3_model, args.e2e)
        else:
            # 旧格式：简单任务列表
            existing_dirs = [d for d in os.listdir(data_base_dir) if os.path.isdir(os.path.join(data_base_dir, d)) and d.isdigit()]
            if existing_dirs:
                data_index = max(int(d) for d in existing_dirs) + 1
            else:
                data_index = 1
            data_dir = os.path.join(data_base_dir, str(data_index))
            os.makedirs(data_dir, exist_ok=True)
            task_description = task_item
            
            execute_single_task(task_description, device, data_dir, use_experience, use_graphrag, current_device_type, use_qwen3_model, args.e2e)
    
    # 等待所有偏好提取任务完成
    if preference_extractor and hasattr(preference_extractor, 'executor'):
        logging.info("Waiting for all preference extraction tasks to complete...")
        preference_extractor.executor.shutdown(wait=True)
        logging.info("All preference extraction tasks completed")
