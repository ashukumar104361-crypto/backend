import './load-env.js';

import {
  FunctionTool,
  Gemini,
  InMemoryRunner,
  LlmAgent,
  isFinalResponse,
  stringifyContent,
} from '@google/adk';

import { z } from 'zod';

// --------------------------------------------------
// 1. Environment Variables
// --------------------------------------------------

const requiredEnvVariables = [
  'GEMINI_API_KEY',
  'BREVO_API_KEY',
  'MAIL_FROM',
];

for (const variable of requiredEnvVariables) {
  if (!process.env[variable]?.trim()) {
    throw new Error(`${variable} is missing from .env`);
  }
}

const GEMINI_MODEL =
  process.env.GEMINI_MODEL || 'gemini-3.5-flash';

// --------------------------------------------------
// 2. Zod Email Validation Schema
// --------------------------------------------------

const emailSchema = z.object({
  recipientEmail: z
    .string()
    .trim()
    .email('Invalid recipient email address'),

  subject: z
    .string()
    .trim()
    .min(1, 'Subject is required')
    .max(200, 'Subject is too long'),

  body: z
    .string()
    .trim()
    .min(1, 'Email body is required')
    .max(20000, 'Email body is too long'),
});

// --------------------------------------------------
// 3. Brevo Send Email Tool
// --------------------------------------------------

const sendEmailTool = new FunctionTool({
  name: 'sendEmail',

  description:
    'Send one professional email to a recipient using the Brevo email API.',

  parameters: emailSchema,

  execute: async (args) => {
    try {
      // Validate tool arguments again before sending
      const validation = emailSchema.safeParse(args);

      if (!validation.success) {
        return {
          status: 'error',
          message: validation.error.issues
            .map((issue) => issue.message)
            .join(', '),
        };
      }

      const {
        recipientEmail,
        subject,
        body,
      } = validation.data;

      // Send email using Brevo API
      const response = await fetch(
        'https://api.brevo.com/v3/smtp/email',
        {
          method: 'POST',

          headers: {
            'api-key': process.env.BREVO_API_KEY,
            'Content-Type': 'application/json',
            accept: 'application/json',
          },

          body: JSON.stringify({
            sender: {
              name: process.env.MAIL_FROM_NAME || 'AI Email Agent',
              email: process.env.MAIL_FROM,
            },

            to: [
              {
                email: recipientEmail,
              },
            ],

            subject,
            textContent: body,
          }),
        }
      );

      const responseText = await response.text();

      let responseData = {};

      if (responseText) {
        try {
          responseData = JSON.parse(responseText);
        } catch {
          responseData = {
            message: responseText,
          };
        }
      }

      // Handle Brevo failure
      if (!response.ok) {
        console.error('Brevo error:', responseData);

        return {
          status: 'error',
          message:
            responseData.message ||
            `Brevo failed with HTTP ${response.status}`,
        };
      }

      // Brevo accepted the email
      console.log('Email accepted by Brevo.');
      console.log('Recipient:', recipientEmail);
      console.log('Message ID:', responseData.messageId);

      return {
        status: 'success',
        message: `Email successfully sent to ${recipientEmail}.`,
        messageId: responseData.messageId || null,
      };

    } catch (error) {
      console.error('Brevo sending exception:', error.message);

      return {
        status: 'error',
        message: error.message || 'Email sending failed.',
      };
    }
  },
});

// --------------------------------------------------
// 4. Create Gemini Agent
// --------------------------------------------------

export const agent = new LlmAgent({
  name: 'email_dispatch_agent',

  model: new Gemini({
    apiKey: process.env.GEMINI_API_KEY,
    model: GEMINI_MODEL,
  }),

  instruction: `
You are an intelligent AI Email Assistant.

Your job is to understand user instructions, prepare professional
emails, and send emails using the sendEmail tool.

RULES:

1. Understand the user's natural-language instruction.

2. Identify the recipient's email address.
   Never invent or guess an email address.

3. If the recipient email address is missing:
   Ask the user to provide it.
   Do not call the sendEmail tool.

4. Generate a professional and relevant email subject.

5. Generate a complete, polite and professional email body.

6. If the user asks to draft, write, prepare, or compose an email
   without asking to send it, DO NOT call sendEmail.
   Return the draft only.

7. If the user clearly requests sending an email and the recipient
   address is available, call sendEmail.

8. Send only ONE email per request.
   Never call sendEmail more than once for the same request.

9. Do not send emails containing content unrelated to the user's
   instruction.

10. Never invent or modify the recipient email address.

11. If the sendEmail tool returns status "success", confirm the
    email was sent.

12. If the sendEmail tool returns status "error", explain that
    sending failed. Never claim it was sent.

13. Keep your final response simple and clear.

14. Do not expose API keys, internal tool information, or secrets.
`,

  tools: [sendEmailTool],
});

// --------------------------------------------------
// 5. ADK Runner
// --------------------------------------------------

const APP_NAME = 'agentic_email_app';
const USER_ID = 'email_user';

// Create ADK runner
const runner = new InMemoryRunner({
  agent,
  appName: APP_NAME,
});

// --------------------------------------------------
// 6. handleUserRequest()
// --------------------------------------------------

export async function handleUserRequest(prompt) {
  if (
    typeof prompt !== 'string' ||
    prompt.trim().length === 0
  ) {
    throw new Error('Prompt must be a non-empty string.');
  }

  const cleanPrompt = prompt.trim();

  // Create a session for the request
  const session = await runner.sessionService.createSession({
    appName: APP_NAME,
    userId: USER_ID,
  });

  let reply = '';
  let emailSent = false;
  let toolError = null;
  let email = null;

  console.log('Running email agent...');
  console.log('Model:', GEMINI_MODEL);

  try {
    for await (const event of runner.runAsync({
      userId: USER_ID,
      sessionId: session.id,

      newMessage: {
        role: 'user',
        parts: [
          {
            text: cleanPrompt,
          },
        ],
      },
    })) {

      // Check for ADK errors
      if (event.errorCode || event.errorMessage) {
        throw new Error(
          `ADK error: ${event.errorCode || ''} ${
            event.errorMessage || ''
          }`.trim()
        );
      }

      const parts = event.content?.parts || [];

      for (const part of parts) {

        // Capture generated email arguments
        if (part.functionCall?.name === 'sendEmail') {
          const args = part.functionCall.args || {};

          email = {
            recipientEmail: args.recipientEmail || null,
            subject: args.subject || null,
            body: args.body || null,
          };
        }

        // Capture tool result
        if (part.functionResponse?.name === 'sendEmail') {
          const toolResponse =
            part.functionResponse.response || {};

          if (toolResponse.status === 'success') {
            emailSent = true;
            toolError = null;
          } else {
            emailSent = false;

            toolError =
              toolResponse.message ||
              'Email sending failed.';
          }
        }
      }

      // Capture final agent response
      if (isFinalResponse(event)) {
        reply = stringifyContent(event).trim();
      }
    }

    // Fallback final response
    if (!reply) {
      if (emailSent) {
        reply = 'Email successfully sent.';
      } else if (toolError) {
        reply = `Email sending failed: ${toolError}`;
      } else {
        reply =
          'I could not complete the request. Please try again.';
      }
    }

    return {
      reply,
      emailSent,
      toolError,
      email,
    };

  } catch (error) {
    console.error('Agent execution failed:', error.message);
    throw error;
  }
}