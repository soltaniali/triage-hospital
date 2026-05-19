"""Test fixtures — sample support ticket texts."""

# Unoptimized ticket with lots of noise
NOISY_TICKET = """
From: john.doe@example.com
Sent: Monday, May 15, 2026 9:30 AM
To: support@company.com
Subject: Payment Failed During Checkout!

Hi Support Team,

I hope this email finds you well. I'm writing to report a serious issue I'm experiencing.

> On Mon, May 15, 2026 at 9:30 AM, John Doe wrote:
> I'm trying to renew my subscription but the payment keeps failing.

The payment gateway keeps throwing an error when I try to pay for my subscription renewal. My invoice ID is INV-2026-0982.

I've tried three different credit cards and all of them fail with the same error message: "Gateway Timeout - Error Code GT-500". This is extremely frustrating as my subscription expires tomorrow.

Please help ASAP!

Best regards,
John Doe
Senior Developer
Acme Corp Inc.
Phone: +1 (555) 123-4567
"""

# Expected optimized version
OPTIMIZED_TICKET = """The payment gateway keeps throwing an error when I try to pay for my subscription renewal. My invoice ID is INV-2026-0982.

I've tried three different credit cards and all of them fail with the same error message: "Gateway Timeout - Error Code GT-500". This is extremely frustrating as my subscription expires tomorrow.

Please help ASAP!

Senior Developer
Acme Corp Inc.
Phone: +1 (555) 123-4567"""

# Short technical bug ticket
BUG_TICKET = "The application crashes with a NullPointerException when clicking the 'Save' button on the settings page. This started after the latest update v2.4.1."

# Financial ticket
INVOICE_TICKET = "I was charged twice for my monthly subscription. Invoice #INV-2026-1100 and #INV-2026-1101 both show the same amount. Please refund one of them."

# Sales inquiry
SALES_TICKET = "I'd like to upgrade my plan from Basic to Enterprise. Can you tell me about the pricing and features included?"

# Complaint ticket
COMPLAINT_TICKET = "Your customer service is terrible. I've been waiting for a response for over two weeks and nobody has gotten back to me about my refund request. This is completely unacceptable."

# Persian tickets (language coverage)
PERSIAN_BUG_TICKET = "اپلیکیشن هنگام کلیک روی دکمه ذخیره کرش می کند و خطای NullPointerException می دهد. بعد از آپدیت نسخه ۲.۴.۱ شروع شد."
PERSIAN_INVOICE_TICKET = "دو بار از حسابم پول کم شده. فاکتور شماره ۱۲۳۴۵ و ۱۲۳۴۶ هر دو یک مبلغ دارند. لطفا یک مورد را برگشت بزنید."
PERSIAN_SALES_TICKET = "می خواهم پلنم را از Basic به Enterprise ارتقا بدهم. لطفا قیمت و امکانات را ارسال کنید."
PERSIAN_COMPLAINT_TICKET = "از پشتیبانی ناراضی هستم. بیش از دو هفته است پاسخی نگرفته ام و درخواست ریفاند هنوز بررسی نشده."
PERSIAN_MIXED_TICKET = "سلام، payment failed با کد ERR-500. لطفا بررسی کنید."

# Duplicate-like tickets for cache testing
DUPLICATE_BUG = "App crashes with NullPointerException when pressing Save button in settings after v2.4.1 update."
SIMILAR_BUG = "The application throws NullPointerException when I click save on settings page. Started after recent update."

# Ticket with no bugs
NO_BUG_TICKET = "What are your business hours? I need to schedule a call with someone from your team."

# Empty / edge case tickets
EMPTY_TICKET = ""
WHITESPACE_TICKET = "   \n  \n  "
